#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vtcore::experimental {

class Value;
using ValuePtr = std::shared_ptr<Value>;

class Value {
public:
    explicit Value(double data = 0.0) : data_(data), grad_(0.0) {}

    [[nodiscard]] double data() const { return data_; }
    [[nodiscard]] double grad() const { return grad_; }

    void set_data(double v) { data_ = v; }
    void zero_grad() { grad_ = 0.0; }

    static ValuePtr constant(double v) {
        return std::make_shared<Value>(v);
    }

    static ValuePtr add(const ValuePtr& a, const ValuePtr& b) {
        auto out = std::make_shared<Value>(a->data_ + b->data_);
        out->prev_ = {a, b};
        out->backward_ = [out, a, b]() {
            a->grad_ += 1.0 * out->grad_;
            b->grad_ += 1.0 * out->grad_;
        };
        return out;
    }

    static ValuePtr mul(const ValuePtr& a, const ValuePtr& b) {
        auto out = std::make_shared<Value>(a->data_ * b->data_);
        out->prev_ = {a, b};
        out->backward_ = [out, a, b]() {
            a->grad_ += b->data_ * out->grad_;
            b->grad_ += a->data_ * out->grad_;
        };
        return out;
    }

    static ValuePtr relu(const ValuePtr& a) {
        auto out = std::make_shared<Value>(a->data_ > 0.0 ? a->data_ : 0.0);
        out->prev_ = {a};
        out->backward_ = [out, a]() {
            a->grad_ += (a->data_ > 0.0 ? 1.0 : 0.0) * out->grad_;
        };
        return out;
    }

    static ValuePtr tanh(const ValuePtr& a) {
        const double t = std::tanh(a->data_);
        auto out = std::make_shared<Value>(t);
        out->prev_ = {a};
        out->backward_ = [out, a, t]() {
            a->grad_ += (1.0 - t * t) * out->grad_;
        };
        return out;
    }

    static ValuePtr sigmoid(const ValuePtr& a) {
        const double s = 1.0 / (1.0 + std::exp(-a->data_));
        auto out = std::make_shared<Value>(s);
        out->prev_ = {a};
        out->backward_ = [out, a, s]() {
            a->grad_ += s * (1.0 - s) * out->grad_;
        };
        return out;
    }

    static ValuePtr neg(const ValuePtr& a) {
        auto out = std::make_shared<Value>(-a->data_);
        out->prev_ = {a};
        out->backward_ = [out, a]() {
            a->grad_ += -1.0 * out->grad_;
        };
        return out;
    }

    static ValuePtr sub(const ValuePtr& a, const ValuePtr& b) {
        return add(a, neg(b));
    }

    static ValuePtr div(const ValuePtr& a, const ValuePtr& b) {
        auto inv = std::make_shared<Value>(1.0 / b->data_);
        inv->prev_ = {b};
        inv->backward_ = [inv, b]() {
            b->grad_ += (-1.0 / (b->data_ * b->data_)) * inv->grad_;
        };
        return mul(a, inv);
    }

    static ValuePtr mse(const ValuePtr& pred, const ValuePtr& target) {
        auto diff = sub(pred, target);
        return mul(diff, diff);
    }

    void backward() {
        std::vector<Value*> topo;
        topo.reserve(256);

        std::unordered_set<Value*> seen;
        seen.reserve(256);

        std::function<void(Value*)> dfs = [&](Value* node) {
            if (seen.find(node) != seen.end()) {
                return;
            }
            seen.insert(node);
            for (const auto& p : node->prev_) {
                dfs(p.get());
            }
            topo.push_back(node);
        };

        dfs(this);
        for (Value* n : topo) {
            n->grad_ = 0.0;
        }

        grad_ = 1.0;
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            if ((*it)->backward_) {
                (*it)->backward_();
            }
        }
    }

private:
    double data_;
    double grad_;
    std::vector<ValuePtr> prev_;
    std::function<void()> backward_;
};

struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<float> data;

    Matrix() = default;
    Matrix(std::size_t r, std::size_t c) : rows(r), cols(c), data(r * c, 0.0f) {}

    float& at(std::size_t r, std::size_t c) { return data[r * cols + c]; }
    const float& at(std::size_t r, std::size_t c) const { return data[r * cols + c]; }
};

inline Matrix matmul(const Matrix& a, const Matrix& b) {
    if (a.cols != b.rows) {
        throw std::runtime_error("matmul shape mismatch");
    }
    Matrix out(a.rows, b.cols);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t k = 0; k < a.cols; ++k) {
            const float av = a.at(i, k);
            for (std::size_t j = 0; j < b.cols; ++j) {
                out.at(i, j) += av * b.at(k, j);
            }
        }
    }
    return out;
}

inline Matrix transpose(const Matrix& m) {
    Matrix out(m.cols, m.rows);
    for (std::size_t i = 0; i < m.rows; ++i) {
        for (std::size_t j = 0; j < m.cols; ++j) {
            out.at(j, i) = m.at(i, j);
        }
    }
    return out;
}

inline void softmax_rows(Matrix& m) {
    for (std::size_t i = 0; i < m.rows; ++i) {
        float mx = -1e30f;
        for (std::size_t j = 0; j < m.cols; ++j) {
            mx = std::max(mx, m.at(i, j));
        }

        float sum = 0.0f;
        for (std::size_t j = 0; j < m.cols; ++j) {
            m.at(i, j) = std::exp(m.at(i, j) - mx);
            sum += m.at(i, j);
        }

        if (sum <= 0.0f) {
            continue;
        }
        const float inv = 1.0f / sum;
        for (std::size_t j = 0; j < m.cols; ++j) {
            m.at(i, j) *= inv;
        }
    }
}

class SingleHeadSelfAttention {
public:
    SingleHeadSelfAttention(std::size_t embed_dim, std::uint64_t seed = 42)
        : d_(embed_dim),
          wq_(embed_dim, embed_dim),
          wk_(embed_dim, embed_dim),
          wv_(embed_dim, embed_dim),
          wo_(embed_dim, embed_dim) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.02f);
        for (auto* m : {&wq_, &wk_, &wv_, &wo_}) {
            for (float& v : m->data) {
                v = nd(rng);
            }
        }
    }

    Matrix forward(const Matrix& tokens) const {
        if (tokens.cols != d_) {
            throw std::runtime_error("attention input dim mismatch");
        }

        Matrix q = matmul(tokens, wq_);
        Matrix k = matmul(tokens, wk_);
        Matrix v = matmul(tokens, wv_);

        Matrix kt = transpose(k);
        Matrix scores = matmul(q, kt);

        const float scale = 1.0f / std::sqrt(static_cast<float>(d_));
        for (float& s : scores.data) {
            s *= scale;
        }

        softmax_rows(scores);
        Matrix ctx = matmul(scores, v);
        Matrix out = matmul(ctx, wo_);
        return out;
    }

private:
    std::size_t d_;
    Matrix wq_;
    Matrix wk_;
    Matrix wv_;
    Matrix wo_;
};

}  // namespace vtcore::experimental
