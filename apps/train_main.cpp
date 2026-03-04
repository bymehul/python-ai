#include "vtcore/vtcore.hpp"

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage() {
    std::cout << "Usage:\n";
    std::cout << "  ./vt_train [--config configs/kev_nvd.ini] [--set key=value ...]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/kev_nvd.ini";
    std::vector<std::string> overrides;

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
        if (arg == "--set") {
            if ((i + 1) >= argc) {
                std::cerr << "--set requires key=value\n";
                return 1;
            }
            overrides.push_back(argv[++i]);
            continue;
        }
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        std::cerr << "Unknown argument: " << arg << "\n";
        print_usage();
        return 1;
    }

    std::string err;
    auto maybe_cfg = vtcore::KeyValueConfig::from_file(config_path, err);
    if (!maybe_cfg.has_value()) {
        std::cerr << err << "\n";
        return 1;
    }
    vtcore::KeyValueConfig cfg = std::move(maybe_cfg.value());

    for (const auto& ov : overrides) {
        const size_t eq = ov.find('=');
        if (eq == std::string::npos) {
            std::cerr << "Invalid --set entry: " << ov << "\n";
            return 1;
        }
        const std::string k = vtcore::trim(ov.substr(0, eq));
        const std::string v = vtcore::trim(ov.substr(eq + 1));
        if (k.empty()) {
            std::cerr << "Invalid --set key in: " << ov << "\n";
            return 1;
        }
        cfg.values[k] = v;
    }

    vtcore::register_builtin_data_sources();

    const std::string source_name = cfg.get_string("source.type", "kev_nvd");
    auto data_source = vtcore::create_data_source(source_name, cfg, err);
    if (!data_source) {
        std::cerr << err << "\n";
        return 1;
    }

    std::vector<vtcore::TextRecord> positives;
    std::vector<vtcore::TextRecord> negatives;
    std::vector<vtcore::KnownEntry> source_negative_lookup;
    if (!data_source->load(positives, negatives, source_negative_lookup, err)) {
        std::cerr << err << "\n";
        return 1;
    }

    vtcore::FeatureConfig feature_cfg;
    feature_cfg.dim = static_cast<uint32_t>(std::max(8, cfg.get_int("feature.dim", 4096)));

    vtcore::TrainConfig train_cfg;
    train_cfg.weak_models = std::max(1, cfg.get_int("train.weak_models", 8));
    train_cfg.weak_epochs = std::max(1, cfg.get_int("train.weak_epochs", 8));
    train_cfg.strong_epochs = std::max(1, cfg.get_int("train.strong_epochs", 44));
    train_cfg.learning_rate = cfg.get_float("train.learning_rate", 0.92f);
    train_cfg.l2 = cfg.get_float("train.l2", 1e-6f);
    train_cfg.teacher_alpha = cfg.get_float("train.teacher_alpha", 0.70f);
    train_cfg.hard_gamma = cfg.get_float("train.hard_gamma", 1.20f);
    train_cfg.threshold = cfg.get_float("train.threshold", 0.50f);
    train_cfg.test_ratio = cfg.get_float("train.test_ratio", 0.20f);
    train_cfg.benchmark_epochs = std::max(1, cfg.get_int("train.benchmark_epochs", 64));

    vtcore::BuildConfig build_cfg;
    build_cfg.seed = cfg.get_u64("build.seed", 42ULL);

    const std::string model_out = cfg.get_string("output.model_path", "exploit_model.vtlib");

    vtcore::FeatureHasher hasher(feature_cfg);
    std::vector<vtcore::PreparedSample> samples;
    std::vector<vtcore::KnownEntry> positive_lookup;
    std::vector<vtcore::KnownEntry> negative_lookup;

    if (!vtcore::prepare_samples(
            hasher,
            positives,
            negatives,
            source_negative_lookup,
            samples,
            positive_lookup,
            negative_lookup,
            err)) {
        std::cerr << err << "\n";
        return 1;
    }

    vtcore::RuntimeModel runtime;
    vtcore::TrainMetrics metrics;
    if (!vtcore::train_and_build_runtime(
            samples,
            hasher.dim(),
            positive_lookup,
            negative_lookup,
            train_cfg,
            build_cfg,
            runtime,
            metrics,
            err)) {
        std::cerr << err << "\n";
        return 1;
    }

    if (!vtcore::save_runtime_model(model_out, runtime, err)) {
        std::cerr << err << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Library mode: vtcore reusable training API\n";
    std::cout << "Source type: " << source_name << "\n";
    std::cout << "Positives loaded: " << positives.size() << "\n";
    std::cout << "Negatives loaded: " << negatives.size() << "\n";
    std::cout << "Exact positive keys: " << positive_lookup.size() << "\n";
    std::cout << "Exact negative keys: " << negative_lookup.size() << "\n";
    std::cout << "Feature dim: " << runtime.dim << "\n";
    std::cout << "\n";
    std::cout << "Phase 1 - CPU training\n";
    std::cout << "  train time: " << metrics.cpu_train_seconds << "s\n";
    std::cout << "  test accuracy: " << metrics.cpu_test_accuracy << "\n";
    std::cout << "\n";
    std::cout << "Phase 2 - Parallel training\n";
    std::cout << "  train time: " << metrics.parallel_train_seconds << "s\n";
    std::cout << "  test accuracy: " << metrics.parallel_test_accuracy << "\n";
    std::cout << "\n";
    std::cout << "Benchmark\n";
    std::cout << "  benchmark rows: " << metrics.benchmark_rows << "\n";
    std::cout << "  CPU time: " << metrics.benchmark_cpu_seconds << "s\n";
    std::cout << "  Parallel time: " << metrics.benchmark_parallel_seconds << "s\n";
    std::cout << "  speedup: " << metrics.benchmark_speedup << "x\n";
    std::cout << "\n";
    std::cout << "Saved model: " << model_out << "\n";
    return 0;
}
