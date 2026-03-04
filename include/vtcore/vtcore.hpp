#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vtcore {

struct TextRecord {
    std::string text;
    int label = 0;
    std::string key;
    std::string summary;
};

struct KnownEntry {
    std::string key;
    std::string summary;
};

struct SparseVector {
    std::vector<uint32_t> idx;
    std::vector<float> val;
};

struct PreparedSample {
    SparseVector x;
    int label = 0;
    std::string key;
    std::string summary;
};

struct KeyValueConfig {
    std::unordered_map<std::string, std::string> values;

    static std::optional<KeyValueConfig> from_file(const std::string& path, std::string& err);

    std::string get_string(const std::string& key, const std::string& fallback = "") const;
    int get_int(const std::string& key, int fallback) const;
    std::uint64_t get_u64(const std::string& key, std::uint64_t fallback) const;
    float get_float(const std::string& key, float fallback) const;
    bool get_bool(const std::string& key, bool fallback) const;
};

class IDataSource {
public:
    virtual ~IDataSource() = default;

    virtual bool load(
        std::vector<TextRecord>& positives,
        std::vector<TextRecord>& negatives,
        std::vector<KnownEntry>& lookup_non_exploited,
        std::string& err) = 0;
};

using DataSourceFactory = std::function<std::unique_ptr<IDataSource>(const KeyValueConfig& cfg, std::string& err)>;

void register_data_source(const std::string& name, DataSourceFactory factory);
std::vector<std::string> list_data_sources();
std::unique_ptr<IDataSource> create_data_source(const std::string& name, const KeyValueConfig& cfg, std::string& err);
void register_builtin_data_sources();

struct FeatureConfig {
    uint32_t dim = 4096U;
};

struct TrainConfig {
    int weak_models = 8;
    int weak_epochs = 8;
    int strong_epochs = 44;
    float learning_rate = 0.92f;
    float l2 = 1e-6f;
    float teacher_alpha = 0.70f;
    float hard_gamma = 1.20f;
    float threshold = 0.50f;
    float test_ratio = 0.20f;
    int benchmark_epochs = 64;
};

struct BuildConfig {
    std::uint64_t seed = 42;
};

struct TrainMetrics {
    size_t total_samples = 0;
    size_t train_samples = 0;
    size_t test_samples = 0;

    double cpu_train_seconds = 0.0;
    double parallel_train_seconds = 0.0;
    float cpu_test_accuracy = 0.0f;
    float parallel_test_accuracy = 0.0f;

    size_t benchmark_rows = 0;
    double benchmark_cpu_seconds = 0.0;
    double benchmark_parallel_seconds = 0.0;
    double benchmark_speedup = 0.0;
};

struct RuntimeModel {
    std::vector<float> weights;
    float bias = 0.0f;
    uint32_t dim = 0U;
    float threshold = 0.50f;
    std::unordered_map<std::string, std::string> positive_lookup;
    std::unordered_map<std::string, std::string> negative_lookup;
};

enum class MatchType {
    ExactPositive,
    ExactNegative,
    ModelScore,
};

struct QueryResult {
    MatchType match_type = MatchType::ModelScore;
    bool exploited = false;
    float confidence = 0.0f;
    float threshold = 0.5f;
    std::string normalized_key;
    std::string details;
};

class FeatureHasher {
public:
    explicit FeatureHasher(const FeatureConfig& cfg);
    [[nodiscard]] uint32_t dim() const;
    SparseVector vectorize(const std::string& text) const;

private:
    uint32_t dim_;
};

bool prepare_samples(
    const FeatureHasher& hasher,
    const std::vector<TextRecord>& positives,
    const std::vector<TextRecord>& negatives,
    const std::vector<KnownEntry>& source_negative_lookup,
    std::vector<PreparedSample>& out_samples,
    std::vector<KnownEntry>& out_positive_lookup,
    std::vector<KnownEntry>& out_negative_lookup,
    std::string& err);

bool train_and_build_runtime(
    const std::vector<PreparedSample>& samples,
    uint32_t feature_dim,
    const std::vector<KnownEntry>& positive_lookup,
    const std::vector<KnownEntry>& negative_lookup,
    const TrainConfig& train_cfg,
    const BuildConfig& build_cfg,
    RuntimeModel& out_model,
    TrainMetrics& out_metrics,
    std::string& err);

bool save_runtime_model(const std::string& path, const RuntimeModel& model, std::string& err);
std::optional<RuntimeModel> load_runtime_model(const std::string& path, std::string& err);

QueryResult infer(const RuntimeModel& model, const FeatureHasher& hasher, const std::string& query);

std::string normalize_key(const std::string& value);
std::string trim(const std::string& value);

}  // namespace vtcore
