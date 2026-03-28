#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
#include <unordered_map>
#include <cmath>

#include "json.hpp"
using json = nlohmann::json;

#include <Eigen/Dense>

// 定義一個 RowMajor 的動態大小矩陣型別，對標 numpy array
typedef Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> MatrixXfRow;

// 定義一個儲存張量資訊的捷徑
struct Tensor {
  float* data = nullptr;
  int row = 0;
  int col = 0;

  // 隨時返回一個 Eigen 對應矩陣 (Zero-copy)
  Eigen::Map<MatrixXfRow> map() const {
    return Eigen::Map<MatrixXfRow>(data, row, col);
  }
};

// =============================
// Activation function: GELU 
// =============================
Eigen::MatrixXf gelu(const Eigen::MatrixXf& x) {
    // GELU 常數
    const float sqrt_2_over_pi = std::sqrt(2.0f / M_PI);
    const float coef = 0.044715f;
    
    // x^3
    Eigen::MatrixXf x3 = x.array().pow(3.0f);
    // inner = sqrt(2/pi) * (x + 0.044715 * x^3)
    Eigen::MatrixXf inner = sqrt_2_over_pi * (x + coef * x3);
    // ret = 0.5 * x * (1 + tanh(inner))
    return 0.5f * x.array() * (1.0f + inner.array().tanh());
}

// =============================
// Module: Linear layer (Fully Connected Layer)
// =============================
struct Linear {
    Tensor weight;
    Tensor bias;

    Linear(Tensor w, Tensor b) : weight(w), bias(b) {}

    // 對應 Python 的 : def __call__(self, x): return x @ W + b
    Eigen::MatrixXf forward(const Eigen::MatrixXf& x) {
        // x 的維度通常是 (seq_len, embedding_dim)
        // W 的維度是 (embedding_dim, out_dim)
        // b 的維度是 (1, out_dim)
        
        // 矩陣乘法
        Eigen::MatrixXf out = x * weight.map();
        
        // 加上 bias。因為 bias 是 1D (row vector)，我們要用 rowwise() 來做廣播 (Broadcasting)
        out.rowwise() += bias.map().row(0);
        return out;
    }
};

// =============================
// Module: LayerNorm
// =============================
struct LayerNorm {
  Tensor weight;
  Tensor bias;
  float eps;
  LayerNorm(Tensor w, Tensor b, float epsilon = 1e-5) : weight(w), bias(b), eps(epsilon) {}

  Eigen::MatrixXf forward(const Eigen::MatrixXf& x) {
      // 1. 計算每個 row (seq_len) 的平均值 (mean)
      Eigen::VectorXf mean = x.rowwise().mean();
      
      // 2. x - mean (Centered)
      Eigen::MatrixXf centered = x.colwise() - mean;
      
      // 3. 計算每個 row 的變異數 (variance)
      Eigen::VectorXf var = (centered.array().square()).matrix().rowwise().mean();
      
      // 4. 計算標準差 (standard deviation) = sqrt(var + eps)
      Eigen::VectorXf std = (var.array() + eps).sqrt();
      
      // 5. 正規化 (Normalized) x_norm = centered / std
      Eigen::MatrixXf normalized = centered.array().colwise() / std.array();
      
      // 6. 乘上 weight 並加上 bias: (x_norm * weight) + bias
      // 因為 weight 和 bias 是 1D array，我們要用 broadcasting
      Eigen::MatrixXf out = normalized.array().rowwise() * weight.map().row(0).array();
      out.rowwise() += bias.map().row(0);
      
      return out;
  }
};

// 宣告一個全域或類別內的變數來存放所有的 Tensor，確保生命週期夠長
std::vector<char> global_byte_buffer;
std::unordered_map<std::string, Tensor> state_dict;

void load_safetensors(const std::string& filename) {
    // 以二進制 (binary) 和尋址到檔尾 (ate) 的模式開啟，以便獲取檔案大小
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "Failed to open " << filename << "\n";
        std::cerr << "Please ensure the model file is downloaded.\n";
        return;
    }

    std::streamsize file_size = file.tellg();
    file.seekg(0, std::ios::beg); // 回到檔案開頭

    // 1. 讀取前 8 bytes (通常是 Little-Endian) 來取得 JSON 標頭的長度 N
    uint64_t header_len = 0;
    file.read(reinterpret_cast<char*>(&header_len), 8);

    std::cout << "File size: " << file_size << " bytes\n";
    std::cout << "JSON Header length: " << header_len << " bytes\n";

    // 2. 讀取長度為 N 的 JSON 標頭
    std::string header_json_str(header_len, '\0');
    file.read(&header_json_str[0], header_len);

    // TODO: 使用 nlohmann::json 來解析這個字串
    auto header = json::parse(header_json_str);
    // std::cout << header.dump(4) << std::endl;
    
    // (為了不洗版，我們先印出前 200 個字元確認看看)
    std::cout << "Header snippet: " << header_json_str.substr(0, 200) << "...\n";

    // 3. 剩下的檔案為原始的二進制權重資料
    std::streamsize binary_data_size = file_size - 8 - header_len;
    global_byte_buffer.resize(binary_data_size);
    file.read(global_byte_buffer.data(), binary_data_size);

    std::cout << "Successfully loaded " << binary_data_size / (1024*1024) << " MB of raw tensor data.\n";
    
    // 之後我們會根據 JSON 內的 "data_offsets" 屬性
    // 將 byte_buffer 切段，並載入到 Eigen 的 Matrix / Tensor 物件中
    // 走訪所有 JSON 節點，儲存 F32 的張量
    for (auto& el : header.items()) {
      std::string key = el.key();
      if (key == "__metadata__") continue;

      auto layer_info = el.value();
      std::string dtype = layer_info["dtype"];
      
      if (dtype == "F32") {
          std::vector<int> shape = layer_info["shape"];
          std::vector<size_t> offsets = layer_info["data_offsets"];
          
          Tensor t;
          t.data = reinterpret_cast<float*>(global_byte_buffer.data() + offsets[0]);
          // 若是一維權重（像是 bias），將 rows 設為 1
          t.row = shape.size() == 1 ? 1 : shape[0];
          t.col = shape.size() == 1 ? shape[0] : shape[1];
          
          state_dict[key] = t;
      }
  }
  std::cout << "Parsed " << state_dict.size() << " tensors from the header.\n";
  std::cout << "Example tensor key: " << state_dict.begin()->first << ", shape: (" 
            << state_dict.begin()->second.row << ", " 
            << state_dict.begin()->second.col << ")\n";
}

int main() {
    // 指向正確的路徑 (相對於 build 資料夾)
    std::string model_path = "../gpt2.safetensors"; 
    
    std::cout << "Loading Safetensors..." << std::endl;
    load_safetensors(model_path);

    // -- 測試 Linear 與 LayerNorm 是否能運作 --
    if (state_dict.count("h.0.ln_1.weight")) {
        LayerNorm ln_1(state_dict["h.0.ln_1.weight"], state_dict["h.0.ln_1.bias"]);
        std::cout << "\n[Test] h.0.ln_1 (LayerNorm) created successfully.\n";
        
        // 丟一個隨機的 2x768 矩陣進去測試
        Eigen::MatrixXf dummy_input = Eigen::MatrixXf::Random(2, 768);
        Eigen::MatrixXf out = ln_1.forward(dummy_input);
        std::cout << "LayerNorm output shape: " << out.rows() << "x" << out.cols() << "\n";
    }

    if (state_dict.count("h.0.mlp.c_fc.weight")) {
        Linear mlp_fc(state_dict["h.0.mlp.c_fc.weight"], state_dict["h.0.mlp.c_fc.bias"]);
        std::cout << "[Test] h.0.mlp.c_fc (Linear) created successfully.\n";
    }
    
    std::cout << "Step 3 Finished!\n";
    
    return 0;
}