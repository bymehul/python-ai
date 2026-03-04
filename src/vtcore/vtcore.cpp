#include "vtcore/vtcore.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_set>

#include <omp.h>

namespace vtcore {

namespace {

using Clock = std::chrono::high_resolution_clock;

std::string lower_ascii(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (char c : in) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

std::vector<std::string> parse_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool in_quotes = false;

    for (size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (ch == '"') {
            if (in_quotes && (i + 1) < line.size() && line[i + 1] == '"') {
                field.push_back('"');
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
            continue;
        }
        if (ch == ',' && !in_quotes) {
            fields.push_back(trim(field));
            field.clear();
            continue;
        }
        field.push_back(ch);
    }
    fields.push_back(trim(field));
    return fields;
}

int find_header_index(const std::unordered_map<std::string, int>& header_map,
                      const std::vector<std::string>& candidates) {
    for (const auto& name : candidates) {
        const auto it = header_map.find(lower_ascii(name));
        if (it != header_map.end()) {
            return it->second;
        }
    }
    return -1;
}

std::string get_col(const std::vector<std::string>& row, int idx) {
    if (idx < 0) {
        return "";
    }
    const size_t u = static_cast<size_t>(idx);
    if (u >= row.size()) {
        return "";
    }
    return trim(row[u]);
}

uint64_t mix64(uint64_t x) {
    x ^= x >> 30U;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27U;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31U;
    return x;
}

uint64_t fnv1a(std::string_view s) {
    uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char c : s) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::vector<std::string> tokenize_ascii(const std::string& input) {
    std::vector<std::string> tokens;
    tokens.reserve(32);
    std::string token;
    token.reserve(24);

    for (char ch : input) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (std::isalnum(u) != 0 || ch == '-' || ch == '_' || ch == '/' || ch == '.') {
            token.push_back(static_cast<char>(std::tolower(u)));
        } else if (!token.empty()) {
            tokens.push_back(token);
            token.clear();
        }
    }
    if (!token.empty()) {
        tokens.push_back(token);
    }
    return tokens;
}

float sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

struct LinearModel {
    std::vector<float> w;
    float b = 0.0f;
};

float dot_sparse(const std::vector<float>& w, float b, const SparseVector& x) {
    float out = b;
    for (size_t i = 0; i < x.idx.size(); ++i) {
        out += w[x.idx[i]] * x.val[i];
    }
    return out;
}

float predict_prob(const LinearModel& model, const SparseVector& x) {
    return sigmoid(dot_sparse(model.w, model.b, x));
}

LinearModel train_logreg_cpu(const std::vector<PreparedSample>& samples,
                             const std::vector<size_t>& train_indices,
                             uint32_t dim,
                             int epochs,
                             float lr,
                             float l2,
                             const std::vector<float>* teacher_probs,
                             float teacher_alpha,
                             float hard_gamma) {
    LinearModel model;
    model.w.assign(dim, 0.0f);
    model.b = 0.0f;

    if (train_indices.empty()) {
        return model;
    }

    std::vector<float> grad(dim, 0.0f);
    const float inv_n = 1.0f / static_cast<float>(train_indices.size());

    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::fill(grad.begin(), grad.end(), 0.0f);
        float grad_b = 0.0f;

        for (size_t idx : train_indices) {
            const PreparedSample& s = samples[idx];
            const float p = predict_prob(model, s.x);
            const float y = static_cast<float>(s.label);

            float target = y;
            if (teacher_probs != nullptr) {
                target = teacher_alpha * y + (1.0f - teacher_alpha) * (*teacher_probs)[idx];
            }

            const float hard = 1.0f + hard_gamma * std::fabs(p - y);
            const float err = (p - target) * hard;

            for (size_t k = 0; k < s.x.idx.size(); ++k) {
                grad[s.x.idx[k]] += err * s.x.val[k];
            }
            grad_b += err;
        }

        const float decay = 1.0f - lr * l2;
        for (uint32_t j = 0; j < dim; ++j) {
            model.w[j] = model.w[j] * decay - lr * grad[j] * inv_n;
        }
        model.b -= lr * grad_b * inv_n;
    }

    return model;
}

LinearModel train_logreg_parallel(const std::vector<PreparedSample>& samples,
                                  const std::vector<size_t>& train_indices,
                                  uint32_t dim,
                                  int epochs,
                                  float lr,
                                  float l2,
                                  const std::vector<float>* teacher_probs,
                                  float teacher_alpha,
                                  float hard_gamma) {
    LinearModel model;
    model.w.assign(dim, 0.0f);
    model.b = 0.0f;

    if (train_indices.empty()) {
        return model;
    }

    const int threads = std::max(1, omp_get_max_threads());
    std::vector<float> grad_all(static_cast<size_t>(threads) * dim, 0.0f);
    std::vector<float> grad_b_all(static_cast<size_t>(threads), 0.0f);
    std::vector<float> grad(dim, 0.0f);

    const float inv_n = 1.0f / static_cast<float>(train_indices.size());

    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::fill(grad_all.begin(), grad_all.end(), 0.0f);
        std::fill(grad_b_all.begin(), grad_b_all.end(), 0.0f);

#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < train_indices.size(); ++i) {
            const int tid = omp_get_thread_num();
            float* thread_grad = grad_all.data() + static_cast<size_t>(tid) * dim;

            const size_t idx = train_indices[i];
            const PreparedSample& s = samples[idx];
            const float p = predict_prob(model, s.x);
            const float y = static_cast<float>(s.label);

            float target = y;
            if (teacher_probs != nullptr) {
                target = teacher_alpha * y + (1.0f - teacher_alpha) * (*teacher_probs)[idx];
            }

            const float hard = 1.0f + hard_gamma * std::fabs(p - y);
            const float err = (p - target) * hard;

            for (size_t k = 0; k < s.x.idx.size(); ++k) {
                thread_grad[s.x.idx[k]] += err * s.x.val[k];
            }
            grad_b_all[tid] += err;
        }

        std::fill(grad.begin(), grad.end(), 0.0f);
        float grad_b = 0.0f;

        for (int t = 0; t < threads; ++t) {
            const float* tg = grad_all.data() + static_cast<size_t>(t) * dim;
            grad_b += grad_b_all[t];
            for (uint32_t j = 0; j < dim; ++j) {
                grad[j] += tg[j];
            }
        }

        const float decay = 1.0f - lr * l2;
        for (uint32_t j = 0; j < dim; ++j) {
            model.w[j] = model.w[j] * decay - lr * grad[j] * inv_n;
        }
        model.b -= lr * grad_b * inv_n;
    }

    return model;
}

std::vector<float> build_teacher_probs(const std::vector<PreparedSample>& samples,
                                       const std::vector<size_t>& train_indices,
                                       const TrainConfig& cfg,
                                       uint32_t dim,
                                       uint64_t seed) {
    std::vector<float> teacher(samples.size(), 0.5f);
    if (train_indices.empty() || cfg.weak_models <= 0) {
        for (size_t idx : train_indices) {
            teacher[idx] = static_cast<float>(samples[idx].label);
        }
        return teacher;
    }

    std::vector<float> acc(samples.size(), 0.0f);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> pick(0, train_indices.size() - 1);

    for (int m = 0; m < cfg.weak_models; ++m) {
        std::vector<size_t> boot;
        boot.reserve(train_indices.size());
        for (size_t i = 0; i < train_indices.size(); ++i) {
            boot.push_back(train_indices[pick(rng)]);
        }

        const LinearModel weak = train_logreg_cpu(
            samples,
            boot,
            dim,
            cfg.weak_epochs,
            cfg.learning_rate * 0.90f,
            cfg.l2,
            nullptr,
            1.0f,
            0.35f);

        for (size_t idx : train_indices) {
            acc[idx] += predict_prob(weak, samples[idx].x);
        }
    }

    const float inv = 1.0f / static_cast<float>(cfg.weak_models);
    for (size_t idx : train_indices) {
        teacher[idx] = acc[idx] * inv;
    }
    return teacher;
}

float accuracy(const LinearModel& model,
               const std::vector<PreparedSample>& samples,
               const std::vector<size_t>& indices,
               float threshold) {
    if (indices.empty()) {
        return 0.0f;
    }
    size_t ok = 0;
    for (size_t idx : indices) {
        const float p = predict_prob(model, samples[idx].x);
        const int pred = (p >= threshold) ? 1 : 0;
        if (pred == samples[idx].label) {
            ++ok;
        }
    }
    return static_cast<float>(ok) / static_cast<float>(indices.size());
}

struct Split {
    std::vector<size_t> train;
    std::vector<size_t> test;
};

Split stratified_split(const std::vector<PreparedSample>& samples, float test_ratio, uint64_t seed) {
    std::vector<size_t> pos;
    std::vector<size_t> neg;
    pos.reserve(samples.size());
    neg.reserve(samples.size());

    for (size_t i = 0; i < samples.size(); ++i) {
        if (samples[i].label == 1) {
            pos.push_back(i);
        } else {
            neg.push_back(i);
        }
    }

    std::mt19937_64 rng(seed);
    std::shuffle(pos.begin(), pos.end(), rng);
    std::shuffle(neg.begin(), neg.end(), rng);

    const size_t pos_cut = static_cast<size_t>(std::floor(static_cast<double>(pos.size()) * (1.0 - test_ratio)));
    const size_t neg_cut = static_cast<size_t>(std::floor(static_cast<double>(neg.size()) * (1.0 - test_ratio)));

    Split split;
    split.train.reserve(pos_cut + neg_cut);
    split.test.reserve((pos.size() - pos_cut) + (neg.size() - neg_cut));

    split.train.insert(split.train.end(), pos.begin(), pos.begin() + static_cast<std::ptrdiff_t>(pos_cut));
    split.train.insert(split.train.end(), neg.begin(), neg.begin() + static_cast<std::ptrdiff_t>(neg_cut));
    split.test.insert(split.test.end(), pos.begin() + static_cast<std::ptrdiff_t>(pos_cut), pos.end());
    split.test.insert(split.test.end(), neg.begin() + static_cast<std::ptrdiff_t>(neg_cut), neg.end());

    std::shuffle(split.train.begin(), split.train.end(), rng);
    std::shuffle(split.test.begin(), split.test.end(), rng);
    return split;
}

size_t benchmark_multiplier(size_t train_count) {
    if (train_count == 0U) {
        return 1U;
    }
    const size_t target_rows = 30000U;
    size_t mult = target_rows / train_count;
    if (mult < 1U) {
        mult = 1U;
    }
    if (mult > 12U) {
        mult = 12U;
    }
    return mult;
}

template <typename T>
void write_binary(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), static_cast<std::streamsize>(sizeof(T)));
}

template <typename T>
void read_binary(std::ifstream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), static_cast<std::streamsize>(sizeof(T)));
}

void write_string(std::ofstream& out, const std::string& s) {
    uint32_t len = static_cast<uint32_t>(s.size());
    write_binary(out, len);
    if (len > 0U) {
        out.write(s.data(), static_cast<std::streamsize>(len));
    }
}

std::string read_string(std::ifstream& in) {
    uint32_t len = 0U;
    read_binary(in, len);
    std::string out(len, '\0');
    if (len > 0U) {
        in.read(out.data(), static_cast<std::streamsize>(len));
    }
    return out;
}

std::unordered_map<std::string, DataSourceFactory>& registry() {
    static std::unordered_map<std::string, DataSourceFactory> map;
    return map;
}

class GenericCsvSource final : public IDataSource {
public:
    explicit GenericCsvSource(const KeyValueConfig& cfg)
        : cfg_(cfg) {}

    bool load(std::vector<TextRecord>& positives,
              std::vector<TextRecord>& negatives,
              std::vector<KnownEntry>& lookup_non_exploited,
              std::string& err) override {
        const std::string path = cfg_.get_string("source.csv_path", "");
        if (path.empty()) {
            err = "generic_csv source requires source.csv_path";
            return false;
        }

        std::ifstream in(path);
        if (!in) {
            err = "cannot open csv: " + path;
            return false;
        }

        std::string header;
        if (!std::getline(in, header)) {
            err = "csv is empty: " + path;
            return false;
        }

        const auto headers = parse_csv_line(header);
        std::unordered_map<std::string, int> hm;
        hm.reserve(headers.size() * 2U + 1U);
        for (size_t i = 0; i < headers.size(); ++i) {
            hm[lower_ascii(trim(headers[i]))] = static_cast<int>(i);
        }

        const std::string text_col = lower_ascii(cfg_.get_string("source.text_column", "text"));
        const std::string label_col = lower_ascii(cfg_.get_string("source.label_column", "label"));
        const std::string key_col = lower_ascii(cfg_.get_string("source.key_column", "key"));
        const std::string summary_col = lower_ascii(cfg_.get_string("source.summary_column", "summary"));

        const int text_idx = find_header_index(hm, {text_col});
        const int label_idx = find_header_index(hm, {label_col});
        const int key_idx = find_header_index(hm, {key_col});
        const int summary_idx = find_header_index(hm, {summary_col});

        if (text_idx < 0 || label_idx < 0) {
            err = "source.text_column or source.label_column not found in csv";
            return false;
        }

        std::unordered_set<std::string> positive_labels;
        std::string pos_raw = cfg_.get_string("source.positive_values", "1,true,yes,positive,exploited");
        std::stringstream ss(pos_raw);
        std::string token;
        while (std::getline(ss, token, ',')) {
            token = lower_ascii(trim(token));
            if (!token.empty()) {
                positive_labels.insert(token);
            }
        }

        std::unordered_set<std::string> neg_keys_seen;

        std::string line;
        while (std::getline(in, line)) {
            if (trim(line).empty()) {
                continue;
            }
            auto row = parse_csv_line(line);
            const std::string text = get_col(row, text_idx);
            const std::string label_s = lower_ascii(get_col(row, label_idx));
            std::string key = get_col(row, key_idx);
            std::string summary = get_col(row, summary_idx);

            if (text.empty()) {
                continue;
            }

            const bool is_positive = (positive_labels.find(label_s) != positive_labels.end());
            TextRecord rec;
            rec.text = text;
            rec.label = is_positive ? 1 : 0;
            rec.key = key;
            rec.summary = summary;

            if (is_positive) {
                positives.push_back(std::move(rec));
            } else {
                if (!key.empty()) {
                    const std::string normalized = normalize_key(key);
                    if (!normalized.empty() && neg_keys_seen.insert(normalized).second) {
                        lookup_non_exploited.push_back(KnownEntry{normalized, summary.empty() ? "negative class" : summary});
                    }
                }
                negatives.push_back(std::move(rec));
            }
        }

        if (positives.empty() || negatives.empty()) {
            err = "generic_csv source requires both positive and negative rows";
            return false;
        }
        return true;
    }

private:
    KeyValueConfig cfg_;
};

class KevNvdSource final : public IDataSource {
public:
    explicit KevNvdSource(const KeyValueConfig& cfg)
        : cfg_(cfg),
          kev_csv_(cfg.get_string("source.kev_csv", "known_exploited_vulnerabilities.csv")),
          nvd_dir_(cfg.get_string("source.nvd_dir", "/home/iota09/Desktop/sast/datasets/extracted/nvd")),
          max_negative_samples_(static_cast<size_t>(std::max(1, cfg.get_int("source.max_negative_samples", 14000)))),
          negative_multiplier_(static_cast<size_t>(std::max(1, cfg.get_int("source.negative_multiplier", 3)))),
          seed_(cfg.get_u64("source.seed", 42ULL)),
          save_all_nonkev_lookup_(cfg.get_bool("source.save_all_nonkev_lookup", true)) {}

    bool load(std::vector<TextRecord>& positives,
              std::vector<TextRecord>& negatives,
              std::vector<KnownEntry>& lookup_non_exploited,
              std::string& err) override {
        std::vector<KnownEntry> kev_entries;
        std::unordered_set<std::string> kev_set;
        if (!load_kev(positives, kev_entries, kev_set, err)) {
            return false;
        }

        const size_t target_negatives = std::min(
            max_negative_samples_,
            std::max(positives.size(), positives.size() * negative_multiplier_));

        const auto files = list_nvd_files();
        std::vector<std::string> sampled_nonkev;
        std::vector<std::string> all_nonkev;
        sample_nonkev_ids(files, kev_set, target_negatives, sampled_nonkev, all_nonkev);

        std::unordered_set<std::string> used = kev_set;
        for (const auto& cve : all_nonkev) {
            used.insert(cve);
        }

        std::mt19937_64 rng(seed_ + 11ULL);
        build_negative_records(sampled_nonkev, positives, target_negatives, used, negatives);

        if (save_all_nonkev_lookup_) {
            lookup_non_exploited.reserve(all_nonkev.size());
            for (const auto& cve : all_nonkev) {
                lookup_non_exploited.push_back(KnownEntry{cve, "NVD record not in KEV snapshot"});
            }
        } else {
            lookup_non_exploited.reserve(sampled_nonkev.size());
            for (const auto& cve : sampled_nonkev) {
                lookup_non_exploited.push_back(KnownEntry{cve, "NVD sampled non-KEV record"});
            }
        }

        for (const auto& neg : negatives) {
            if (!neg.key.empty() && neg.key.rfind("CVE-", 0) == 0) {
                if (neg.summary.find("Synthetic") != std::string::npos) {
                    lookup_non_exploited.push_back(KnownEntry{neg.key, neg.summary});
                }
            }
        }

        if (positives.empty() || negatives.empty()) {
            err = "kev_nvd source produced empty positives or negatives";
            return false;
        }
        return true;
    }

private:
    bool load_kev(std::vector<TextRecord>& positives,
                  std::vector<KnownEntry>& kev_entries,
                  std::unordered_set<std::string>& kev_set,
                  std::string& err) const {
        std::ifstream in(kev_csv_);
        if (!in) {
            err = "cannot open KEV csv: " + kev_csv_;
            return false;
        }

        std::string header;
        if (!std::getline(in, header)) {
            err = "KEV csv is empty: " + kev_csv_;
            return false;
        }

        const auto headers = parse_csv_line(header);
        std::unordered_map<std::string, int> hm;
        hm.reserve(headers.size() * 2U + 1U);
        for (size_t i = 0; i < headers.size(); ++i) {
            hm[lower_ascii(trim(headers[i]))] = static_cast<int>(i);
        }

        const int cve_idx = find_header_index(hm, {"cveID", "cveId", "cve", "cve_id"});
        const int vendor_idx = find_header_index(hm, {"vendorProject", "vendor"});
        const int product_idx = find_header_index(hm, {"product"});
        const int vuln_idx = find_header_index(hm, {"vulnerabilityName", "name"});
        const int desc_idx = find_header_index(hm, {"shortDescription", "description"});
        const int notes_idx = find_header_index(hm, {"notes"});

        std::unordered_set<std::string> seen;
        seen.reserve(4096);

        std::string line;
        while (std::getline(in, line)) {
            if (trim(line).empty()) {
                continue;
            }
            auto row = parse_csv_line(line);
            std::string cve = normalize_key(get_col(row, cve_idx));
            if (cve.empty()) {
                cve = normalize_key(line);
            }
            if (cve.empty()) {
                continue;
            }
            if (!seen.insert(cve).second) {
                continue;
            }

            const std::string vendor = get_col(row, vendor_idx);
            const std::string product = get_col(row, product_idx);
            const std::string vuln = get_col(row, vuln_idx);
            const std::string desc = get_col(row, desc_idx);
            const std::string notes = get_col(row, notes_idx);

            std::ostringstream text;
            text << cve << ' ';
            if (!vendor.empty()) {
                text << vendor << ' ';
            }
            if (!product.empty()) {
                text << product << ' ';
            }
            if (!vuln.empty()) {
                text << vuln << ' ';
            }
            if (!desc.empty()) {
                text << desc << ' ';
            }
            if (!notes.empty()) {
                text << notes << ' ';
            }
            text << "known exploited in cisa kev catalog";

            std::ostringstream summary;
            if (!vendor.empty()) {
                summary << vendor;
            }
            if (!product.empty()) {
                if (summary.tellp() > 0) {
                    summary << " | ";
                }
                summary << product;
            }
            if (!vuln.empty()) {
                if (summary.tellp() > 0) {
                    summary << " | ";
                }
                summary << vuln;
            }
            if (summary.tellp() == 0) {
                summary << "Known exploited vulnerability";
            }

            positives.push_back(TextRecord{text.str(), 1, cve, summary.str()});
            kev_entries.push_back(KnownEntry{cve, summary.str()});
            kev_set.insert(cve);
        }

        if (positives.size() < 20U) {
            err = "too few KEV positive records loaded";
            return false;
        }
        return true;
    }

    std::vector<std::filesystem::path> list_nvd_files() const {
        std::vector<std::filesystem::path> files;
        std::error_code ec;
        if (!std::filesystem::exists(nvd_dir_, ec)) {
            return files;
        }

        for (const auto& entry : std::filesystem::recursive_directory_iterator(nvd_dir_, ec)) {
            if (ec) {
                break;
            }
            if (!entry.is_regular_file()) {
                continue;
            }
            const auto name = entry.path().filename().string();
            if (name.rfind("nvdcve-2.0-", 0) == 0 && entry.path().extension() == ".json") {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
        return files;
    }

    void sample_nonkev_ids(const std::vector<std::filesystem::path>& files,
                           const std::unordered_set<std::string>& kev_set,
                           size_t target_count,
                           std::vector<std::string>& sampled,
                           std::vector<std::string>& all_nonkev) const {
        sampled.clear();
        all_nonkev.clear();

        sampled.reserve(target_count);
        std::unordered_set<std::string> seen_nonkev;
        seen_nonkev.reserve(target_count * 20U + 1024U);

        static const std::regex cve_regex(R"(CVE-\d{4}-\d{4,7})", std::regex::icase);
        std::mt19937_64 rng(seed_ + 7ULL);
        uint64_t seen_eligible = 0ULL;

        for (const auto& file : files) {
            std::ifstream in(file);
            if (!in) {
                continue;
            }

            std::string line;
            while (std::getline(in, line)) {
                for (std::sregex_iterator it(line.begin(), line.end(), cve_regex), end; it != end; ++it) {
                    const std::string cve = normalize_key(it->str());
                    if (cve.empty()) {
                        continue;
                    }
                    if (kev_set.find(cve) != kev_set.end()) {
                        continue;
                    }
                    if (!seen_nonkev.insert(cve).second) {
                        continue;
                    }

                    all_nonkev.push_back(cve);
                    ++seen_eligible;

                    if (sampled.size() < target_count) {
                        sampled.push_back(cve);
                    } else {
                        const uint64_t pick = rng() % seen_eligible;
                        if (pick < target_count) {
                            sampled[static_cast<size_t>(pick)] = cve;
                        }
                    }
                }
            }
        }
    }

    std::string make_fake_cve(std::mt19937_64& rng, std::unordered_set<std::string>& used) const {
        std::uniform_int_distribution<int> year_dist(2010, 2030);
        std::uniform_int_distribution<int> num_dist(1000, 9999999);
        while (true) {
            const std::string cve = "CVE-" + std::to_string(year_dist(rng)) + "-" + std::to_string(num_dist(rng));
            if (used.insert(cve).second) {
                return cve;
            }
        }
    }

    void build_negative_records(const std::vector<std::string>& sampled_nonkev,
                                const std::vector<TextRecord>& positives,
                                size_t target_count,
                                std::unordered_set<std::string>& used,
                                std::vector<TextRecord>& negatives) const {
        std::mt19937_64 rng(seed_ + 19ULL);

        static const std::array<const char*, 5> templates = {
            "vulnerability listed in NVD but not in CISA KEV no active exploitation evidence",
            "public vulnerability metadata available not categorized as known exploited in KEV",
            "non KEV CVE record baseline sample for non exploited class",
            "tracked vulnerability without known active exploitation status in KEV snapshot",
            "NVD only vulnerability entry no CISA KEV exploitation listing",
        };

        negatives.clear();
        negatives.reserve(target_count);

        for (const auto& cve : sampled_nonkev) {
            if (negatives.size() >= target_count) {
                break;
            }
            if (!used.insert(cve).second) {
                continue;
            }
            const size_t t = static_cast<size_t>(rng() % templates.size());
            const std::string text = cve + " " + templates[t];
            negatives.push_back(TextRecord{text, 0, cve, "NVD record not in KEV snapshot"});
        }

        if (negatives.size() >= target_count) {
            return;
        }

        std::uniform_int_distribution<size_t> src(0U, positives.empty() ? 0U : positives.size() - 1U);

        while (negatives.size() < target_count) {
            const std::string fake = make_fake_cve(rng, used);
            std::string text = fake + " synthetic non exploited fallback sample";

            if (!positives.empty()) {
                const auto tokens = tokenize_ascii(positives[src(rng)].text);
                size_t take = 0;
                for (const auto& tok : tokens) {
                    if (tok.rfind("cve-", 0) == 0) {
                        continue;
                    }
                    text.push_back(' ');
                    text.append(tok);
                    if (++take >= 10) {
                        break;
                    }
                }
            }
            text.append(" not in cisa kev");
            negatives.push_back(TextRecord{text, 0, fake, "Synthetic non-exploited fallback sample"});
        }
    }

    KeyValueConfig cfg_;
    std::string kev_csv_;
    std::string nvd_dir_;
    size_t max_negative_samples_;
    size_t negative_multiplier_;
    uint64_t seed_;
    bool save_all_nonkev_lookup_;
};

}  // namespace

std::string trim(const std::string& value) {
    size_t start = 0;
    while (start < value.size() && std::isspace(static_cast<unsigned char>(value[start])) != 0) {
        ++start;
    }
    size_t end = value.size();
    while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
        --end;
    }
    return value.substr(start, end - start);
}

std::string normalize_key(const std::string& value) {
    static const std::regex cve_regex(R"(CVE-\d{4}-\d{4,7})", std::regex::icase);
    std::smatch m;
    if (std::regex_search(value, m, cve_regex)) {
        return lower_ascii(m.str(0));
    }
    return "";
}

std::optional<KeyValueConfig> KeyValueConfig::from_file(const std::string& path, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot open config file: " + path;
        return std::nullopt;
    }

    KeyValueConfig cfg;
    std::string line;
    std::string section;
    size_t line_no = 0;

    while (std::getline(in, line)) {
        ++line_no;
        std::string s = trim(line);
        if (s.empty() || s[0] == '#' || s[0] == ';') {
            continue;
        }

        if (s.front() == '[' && s.back() == ']') {
            section = lower_ascii(trim(s.substr(1, s.size() - 2)));
            continue;
        }

        const size_t eq = s.find('=');
        if (eq == std::string::npos) {
            err = "invalid config line " + std::to_string(line_no) + ": " + s;
            return std::nullopt;
        }

        std::string key = lower_ascii(trim(s.substr(0, eq)));
        std::string val = trim(s.substr(eq + 1));

        if (!section.empty()) {
            cfg.values[section + "." + key] = val;
        }
        cfg.values[key] = val;
    }

    return cfg;
}

std::string KeyValueConfig::get_string(const std::string& key, const std::string& fallback) const {
    const auto it = values.find(lower_ascii(key));
    if (it == values.end()) {
        return fallback;
    }
    return it->second;
}

int KeyValueConfig::get_int(const std::string& key, int fallback) const {
    const auto it = values.find(lower_ascii(key));
    if (it == values.end()) {
        return fallback;
    }
    try {
        return std::stoi(it->second);
    } catch (...) {
        return fallback;
    }
}

std::uint64_t KeyValueConfig::get_u64(const std::string& key, std::uint64_t fallback) const {
    const auto it = values.find(lower_ascii(key));
    if (it == values.end()) {
        return fallback;
    }
    try {
        return static_cast<std::uint64_t>(std::stoull(it->second));
    } catch (...) {
        return fallback;
    }
}

float KeyValueConfig::get_float(const std::string& key, float fallback) const {
    const auto it = values.find(lower_ascii(key));
    if (it == values.end()) {
        return fallback;
    }
    try {
        return std::stof(it->second);
    } catch (...) {
        return fallback;
    }
}

bool KeyValueConfig::get_bool(const std::string& key, bool fallback) const {
    const auto it = values.find(lower_ascii(key));
    if (it == values.end()) {
        return fallback;
    }
    const std::string s = lower_ascii(it->second);
    if (s == "1" || s == "true" || s == "yes" || s == "on") {
        return true;
    }
    if (s == "0" || s == "false" || s == "no" || s == "off") {
        return false;
    }
    return fallback;
}

void register_data_source(const std::string& name, DataSourceFactory factory) {
    registry()[lower_ascii(name)] = std::move(factory);
}

std::vector<std::string> list_data_sources() {
    std::vector<std::string> names;
    names.reserve(registry().size());
    for (const auto& kv : registry()) {
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());
    return names;
}

std::unique_ptr<IDataSource> create_data_source(const std::string& name, const KeyValueConfig& cfg, std::string& err) {
    const std::string n = lower_ascii(name);
    const auto it = registry().find(n);
    if (it == registry().end()) {
        err = "unknown data source: " + name;
        return nullptr;
    }
    return it->second(cfg, err);
}

void register_builtin_data_sources() {
    static bool once = false;
    if (once) {
        return;
    }
    once = true;

    register_data_source("generic_csv", [](const KeyValueConfig& cfg, std::string& err) {
        (void)err;
        return std::make_unique<GenericCsvSource>(cfg);
    });

    register_data_source("kev_nvd", [](const KeyValueConfig& cfg, std::string& err) {
        (void)err;
        return std::make_unique<KevNvdSource>(cfg);
    });
}

FeatureHasher::FeatureHasher(const FeatureConfig& cfg)
    : dim_(std::max<uint32_t>(8U, cfg.dim)) {}

uint32_t FeatureHasher::dim() const {
    return dim_;
}

SparseVector FeatureHasher::vectorize(const std::string& text) const {
    std::unordered_map<uint32_t, float> acc;
    acc.reserve(256);

    const auto tokens = tokenize_ascii(text);

    for (size_t i = 0; i < tokens.size(); ++i) {
        const uint64_t h = mix64(fnv1a(tokens[i]) ^ 0x9e3779b97f4a7c15ULL);
        const uint32_t idx = static_cast<uint32_t>(h % dim_);
        acc[idx] += 1.0f;

        if ((i + 1) < tokens.size()) {
            const uint64_t h2 = mix64(fnv1a(tokens[i]) ^ (fnv1a(tokens[i + 1]) << 1U) ^ 0x85ebca6bULL);
            const uint32_t idx2 = static_cast<uint32_t>(h2 % dim_);
            acc[idx2] += 0.75f;
        }
    }

    std::string cleaned;
    cleaned.reserve(text.size());
    for (char ch : text) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (std::isalnum(u) != 0 || ch == '-' || ch == ' ') {
            cleaned.push_back(static_cast<char>(std::tolower(u)));
        }
    }

    if (cleaned.size() >= 3) {
        for (size_t i = 0; i + 2 < cleaned.size(); ++i) {
            const uint64_t v = (static_cast<uint64_t>(static_cast<unsigned char>(cleaned[i])) << 16U) |
                               (static_cast<uint64_t>(static_cast<unsigned char>(cleaned[i + 1])) << 8U) |
                               static_cast<uint64_t>(static_cast<unsigned char>(cleaned[i + 2]));
            const uint64_t h = mix64(v * 0x9e3779b185ebca87ULL);
            const uint32_t idx = static_cast<uint32_t>(h % dim_);
            acc[idx] += 0.2f;
        }
    }

    const float len_bucket = static_cast<float>(std::min<size_t>(tokens.size(), 32U));
    const uint32_t len_idx = static_cast<uint32_t>(mix64(0x12345678ULL + static_cast<uint64_t>(len_bucket)) % dim_);
    acc[len_idx] += 0.45f;

    SparseVector out;
    out.idx.reserve(acc.size());
    out.val.reserve(acc.size());

    float norm2 = 0.0f;
    for (const auto& kv : acc) {
        out.idx.push_back(kv.first);
        out.val.push_back(kv.second);
        norm2 += kv.second * kv.second;
    }

    if (norm2 > 0.0f) {
        const float inv = 1.0f / std::sqrt(norm2);
        for (float& v : out.val) {
            v *= inv;
        }
    }

    std::vector<size_t> order(out.idx.size());
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return out.idx[a] < out.idx[b]; });

    SparseVector sorted;
    sorted.idx.reserve(order.size());
    sorted.val.reserve(order.size());
    for (size_t i : order) {
        sorted.idx.push_back(out.idx[i]);
        sorted.val.push_back(out.val[i]);
    }

    return sorted;
}

bool prepare_samples(const FeatureHasher& hasher,
                     const std::vector<TextRecord>& positives,
                     const std::vector<TextRecord>& negatives,
                     const std::vector<KnownEntry>& source_negative_lookup,
                     std::vector<PreparedSample>& out_samples,
                     std::vector<KnownEntry>& out_positive_lookup,
                     std::vector<KnownEntry>& out_negative_lookup,
                     std::string& err) {
    (void)err;
    const size_t total = positives.size() + negatives.size();
    out_samples.clear();
    out_samples.resize(total);

#pragma omp parallel for schedule(dynamic, 32)
    for (size_t i = 0; i < positives.size(); ++i) {
        out_samples[i].x = hasher.vectorize(positives[i].text);
        out_samples[i].label = 1;
        out_samples[i].key = positives[i].key;
        out_samples[i].summary = positives[i].summary;
    }

#pragma omp parallel for schedule(dynamic, 32)
    for (size_t i = 0; i < negatives.size(); ++i) {
        const size_t j = positives.size() + i;
        out_samples[j].x = hasher.vectorize(negatives[i].text);
        out_samples[j].label = 0;
        out_samples[j].key = negatives[i].key;
        out_samples[j].summary = negatives[i].summary;
    }

    std::unordered_map<std::string, std::string> pos_map;
    pos_map.reserve(positives.size() * 2U + 1U);
    for (const auto& p : positives) {
        const std::string key = normalize_key(p.key.empty() ? p.text : p.key);
        if (!key.empty()) {
            pos_map.emplace(key, p.summary);
        }
    }

    std::unordered_map<std::string, std::string> neg_map;
    neg_map.reserve(source_negative_lookup.size() * 2U + negatives.size() + 1U);
    for (const auto& n : source_negative_lookup) {
        const std::string key = normalize_key(n.key);
        if (!key.empty()) {
            neg_map.emplace(key, n.summary);
        }
    }

    for (const auto& n : negatives) {
        const std::string key = normalize_key(n.key);
        if (!key.empty()) {
            neg_map.emplace(key, n.summary);
        }
    }

    out_positive_lookup.clear();
    out_positive_lookup.reserve(pos_map.size());
    for (const auto& kv : pos_map) {
        out_positive_lookup.push_back(KnownEntry{kv.first, kv.second});
    }
    std::sort(out_positive_lookup.begin(), out_positive_lookup.end(), [](const auto& a, const auto& b) {
        return a.key < b.key;
    });

    out_negative_lookup.clear();
    out_negative_lookup.reserve(neg_map.size());
    for (const auto& kv : neg_map) {
        out_negative_lookup.push_back(KnownEntry{kv.first, kv.second});
    }
    std::sort(out_negative_lookup.begin(), out_negative_lookup.end(), [](const auto& a, const auto& b) {
        return a.key < b.key;
    });

    return true;
}

bool train_and_build_runtime(const std::vector<PreparedSample>& samples,
                             uint32_t feature_dim,
                             const std::vector<KnownEntry>& positive_lookup,
                             const std::vector<KnownEntry>& negative_lookup,
                             const TrainConfig& train_cfg,
                             const BuildConfig& build_cfg,
                             RuntimeModel& out_model,
                             TrainMetrics& out_metrics,
                             std::string& err) {
    if (samples.empty()) {
        err = "no samples provided";
        return false;
    }

    const uint32_t dim = std::max<uint32_t>(8U, feature_dim);
    if (dim == 0U) {
        err = "feature dimension is zero";
        return false;
    }

    const Split split = stratified_split(samples, train_cfg.test_ratio, build_cfg.seed);
    if (split.train.empty() || split.test.empty()) {
        err = "invalid split: train or test set is empty";
        return false;
    }

    const auto teacher = build_teacher_probs(samples, split.train, train_cfg, dim, build_cfg.seed + 31ULL);

    const auto t0 = Clock::now();
    const LinearModel cpu_model = train_logreg_cpu(
        samples,
        split.train,
        dim,
        train_cfg.strong_epochs,
        train_cfg.learning_rate,
        train_cfg.l2,
        &teacher,
        train_cfg.teacher_alpha,
        train_cfg.hard_gamma);
    const auto t1 = Clock::now();

    const auto t2 = Clock::now();
    const LinearModel par_model = train_logreg_parallel(
        samples,
        split.train,
        dim,
        train_cfg.strong_epochs,
        train_cfg.learning_rate,
        train_cfg.l2,
        &teacher,
        train_cfg.teacher_alpha,
        train_cfg.hard_gamma);
    const auto t3 = Clock::now();

    const float cpu_acc = accuracy(cpu_model, samples, split.test, train_cfg.threshold);
    const float par_acc = accuracy(par_model, samples, split.test, train_cfg.threshold);

    const size_t mult = benchmark_multiplier(split.train.size());
    std::vector<size_t> bench;
    bench.reserve(split.train.size() * mult);
    for (size_t i = 0; i < mult; ++i) {
        bench.insert(bench.end(), split.train.begin(), split.train.end());
    }

    const auto b0 = Clock::now();
    (void)train_logreg_cpu(
        samples,
        bench,
        dim,
        train_cfg.benchmark_epochs,
        train_cfg.learning_rate,
        train_cfg.l2,
        &teacher,
        train_cfg.teacher_alpha,
        train_cfg.hard_gamma);
    const auto b1 = Clock::now();

    const auto b2 = Clock::now();
    (void)train_logreg_parallel(
        samples,
        bench,
        dim,
        train_cfg.benchmark_epochs,
        train_cfg.learning_rate,
        train_cfg.l2,
        &teacher,
        train_cfg.teacher_alpha,
        train_cfg.hard_gamma);
    const auto b3 = Clock::now();

    out_model.weights = par_model.w;
    out_model.bias = par_model.b;
    out_model.dim = dim;
    out_model.threshold = train_cfg.threshold;

    out_model.positive_lookup.clear();
    out_model.positive_lookup.reserve(positive_lookup.size() * 2U + 1U);
    for (const auto& e : positive_lookup) {
        out_model.positive_lookup.emplace(lower_ascii(e.key), e.summary);
    }

    out_model.negative_lookup.clear();
    out_model.negative_lookup.reserve(negative_lookup.size() * 2U + 1U);
    for (const auto& e : negative_lookup) {
        out_model.negative_lookup.emplace(lower_ascii(e.key), e.summary);
    }

    out_metrics.total_samples = samples.size();
    out_metrics.train_samples = split.train.size();
    out_metrics.test_samples = split.test.size();

    out_metrics.cpu_train_seconds = std::chrono::duration<double>(t1 - t0).count();
    out_metrics.parallel_train_seconds = std::chrono::duration<double>(t3 - t2).count();
    out_metrics.cpu_test_accuracy = cpu_acc;
    out_metrics.parallel_test_accuracy = par_acc;

    out_metrics.benchmark_rows = bench.size();
    out_metrics.benchmark_cpu_seconds = std::chrono::duration<double>(b1 - b0).count();
    out_metrics.benchmark_parallel_seconds = std::chrono::duration<double>(b3 - b2).count();
    out_metrics.benchmark_speedup =
        (out_metrics.benchmark_parallel_seconds > 0.0)
            ? (out_metrics.benchmark_cpu_seconds / out_metrics.benchmark_parallel_seconds)
            : 0.0;

    return true;
}

bool save_runtime_model(const std::string& path, const RuntimeModel& model, std::string& err) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        err = "cannot write model file: " + path;
        return false;
    }

    const std::array<char, 8> magic = {'V', 'T', 'L', 'I', 'B', '0', '1', '\0'};
    const uint32_t version = 1U;
    const uint32_t dim = model.dim;
    const uint32_t pos_count = static_cast<uint32_t>(model.positive_lookup.size());
    const uint32_t neg_count = static_cast<uint32_t>(model.negative_lookup.size());

    if (model.weights.size() != model.dim) {
        err = "model.weights size mismatch";
        return false;
    }

    out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
    write_binary(out, version);
    write_binary(out, dim);
    write_binary(out, model.bias);
    write_binary(out, model.threshold);
    write_binary(out, pos_count);
    write_binary(out, neg_count);

    for (uint32_t i = 0; i < dim; ++i) {
        write_binary(out, model.weights[i]);
    }

    for (const auto& kv : model.positive_lookup) {
        write_string(out, kv.first);
        write_string(out, kv.second);
    }

    for (const auto& kv : model.negative_lookup) {
        write_string(out, kv.first);
        write_string(out, kv.second);
    }

    if (!out) {
        err = "failed while writing model file";
        return false;
    }
    return true;
}

std::optional<RuntimeModel> load_runtime_model(const std::string& path, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open model file: " + path;
        return std::nullopt;
    }

    std::array<char, 8> magic{};
    in.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    const std::array<char, 8> expected = {'V', 'T', 'L', 'I', 'B', '0', '1', '\0'};
    if (magic != expected) {
        err = "invalid model magic";
        return std::nullopt;
    }

    uint32_t version = 0;
    read_binary(in, version);
    if (version != 1U) {
        err = "unsupported model version";
        return std::nullopt;
    }

    RuntimeModel model;
    uint32_t pos_count = 0U;
    uint32_t neg_count = 0U;

    read_binary(in, model.dim);
    read_binary(in, model.bias);
    read_binary(in, model.threshold);
    read_binary(in, pos_count);
    read_binary(in, neg_count);

    model.weights.assign(model.dim, 0.0f);
    for (uint32_t i = 0; i < model.dim; ++i) {
        read_binary(in, model.weights[i]);
    }

    model.positive_lookup.reserve(pos_count * 2U + 1U);
    for (uint32_t i = 0; i < pos_count; ++i) {
        const std::string k = read_string(in);
        const std::string v = read_string(in);
        model.positive_lookup.emplace(lower_ascii(k), v);
    }

    model.negative_lookup.reserve(neg_count * 2U + 1U);
    for (uint32_t i = 0; i < neg_count; ++i) {
        const std::string k = read_string(in);
        const std::string v = read_string(in);
        model.negative_lookup.emplace(lower_ascii(k), v);
    }

    if (!in) {
        err = "failed while reading model file";
        return std::nullopt;
    }
    return model;
}

QueryResult infer(const RuntimeModel& model, const FeatureHasher& hasher, const std::string& query) {
    QueryResult out;
    out.threshold = model.threshold;

    const std::string key = normalize_key(query);
    out.normalized_key = key.empty() ? "" : lower_ascii(key);

    if (!out.normalized_key.empty()) {
        const auto it_pos = model.positive_lookup.find(out.normalized_key);
        if (it_pos != model.positive_lookup.end()) {
            out.match_type = MatchType::ExactPositive;
            out.exploited = true;
            out.confidence = 1.0f;
            out.details = it_pos->second;
            return out;
        }

        const auto it_neg = model.negative_lookup.find(out.normalized_key);
        if (it_neg != model.negative_lookup.end()) {
            out.match_type = MatchType::ExactNegative;
            out.exploited = false;
            out.confidence = 0.99f;
            out.details = it_neg->second;
            return out;
        }
    }

    const SparseVector x = hasher.vectorize(query);
    const float p = sigmoid(dot_sparse(model.weights, model.bias, x));

    out.match_type = MatchType::ModelScore;
    out.confidence = p;
    out.exploited = (p >= model.threshold);
    return out;
}

}  // namespace vtcore
