#include "vtcore/vtcore.hpp"

#include <cctype>
#include <iostream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cout << "Usage:\n";
    std::cout << "  ./vt_ask [--config configs/kev_nvd.ini] [--model exploit_model.vtlib] \"query\"\n";
    std::cout << "Examples:\n";
    std::cout << "  ./vt_ask \"CVE-2023-34362\"\n";
    std::cout << "  ./vt_ask \"fortinet auth bypass exploit\"\n";
}

std::string join(const std::vector<std::string>& items) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) {
            out.push_back(' ');
        }
        out.append(items[i]);
    }
    return out;
}

std::string upper_copy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/kev_nvd.ini";
    std::string model_override;
    std::vector<std::string> query_parts;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--config") {
            if ((i + 1) >= argc) {
                std::cerr << "--config requires a path\n";
                return 1;
            }
            config_path = argv[++i];
            continue;
        }
        if (arg == "--model") {
            if ((i + 1) >= argc) {
                std::cerr << "--model requires a path\n";
                return 1;
            }
            model_override = argv[++i];
            continue;
        }
        if (arg == "--help" || arg == "-h") {
            usage();
            return 0;
        }
        query_parts.push_back(arg);
    }

    if (query_parts.empty()) {
        usage();
        return 1;
    }

    std::string err;
    auto maybe_cfg = vtcore::KeyValueConfig::from_file(config_path, err);
    if (!maybe_cfg.has_value()) {
        std::cerr << err << "\n";
        return 1;
    }
    vtcore::KeyValueConfig cfg = std::move(maybe_cfg.value());

    std::string model_path = model_override.empty()
        ? cfg.get_string("output.model_path", "exploit_model.vtlib")
        : model_override;

    auto maybe_model = vtcore::load_runtime_model(model_path, err);
    if (!maybe_model.has_value()) {
        std::cerr << err << "\n";
        return 1;
    }
    vtcore::RuntimeModel model = std::move(maybe_model.value());

    vtcore::FeatureConfig feature_cfg;
    feature_cfg.dim = model.dim;
    vtcore::FeatureHasher hasher(feature_cfg);

    const std::string query = vtcore::trim(join(query_parts));
    const vtcore::QueryResult result = vtcore::infer(model, hasher, query);

    if (result.match_type == vtcore::MatchType::ExactPositive) {
        std::cout << "Result: EXPLOITED (exact positive match)\n";
        std::cout << "Confidence: 1.0000\n";
        if (!result.normalized_key.empty()) {
            std::cout << "Key: " << upper_copy(result.normalized_key) << "\n";
        }
        if (!result.details.empty()) {
            std::cout << "Details: " << result.details << "\n";
        }
        return 0;
    }

    if (result.match_type == vtcore::MatchType::ExactNegative) {
        std::cout << "Result: NOT_EXPLOITED (exact negative match)\n";
        std::cout << "Confidence: 0.9900\n";
        if (!result.normalized_key.empty()) {
            std::cout << "Key: " << upper_copy(result.normalized_key) << "\n";
        }
        if (!result.details.empty()) {
            std::cout << "Details: " << result.details << "\n";
        }
        return 0;
    }

    std::cout << "Result: " << (result.exploited ? "EXPLOITED" : "NOT_EXPLOITED") << "\n";
    std::cout << "Confidence: " << result.confidence << "\n";
    std::cout << "Threshold: " << result.threshold << "\n";

    if (!result.normalized_key.empty()) {
        std::cout << "Key lookup: " << upper_copy(result.normalized_key) << " not found in exact maps\n";
    }

    return 0;
}

