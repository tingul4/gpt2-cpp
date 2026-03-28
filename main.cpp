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

// =============================
// Module: Self-Attention
// =============================
struct SelfAttention {
    Linear c_attn;
    Linear c_proj;
    int n_heads;
    int head_dim;

    SelfAttention(Tensor c_attn_w, Tensor c_attn_b, 
                  Tensor c_proj_w, Tensor c_proj_b, 
                  int num_heads, int n_embd) 
        : c_attn(c_attn_w, c_attn_b), 
          c_proj(c_proj_w, c_proj_b), 
          n_heads(num_heads), 
          head_dim(n_embd / num_heads) {}

    // 實作 Softmax 函數
    // 提示: softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
    // 請注意，這裡的輸入 attention_scores 可能是一個 (seq_len, seq_len) 的矩陣
    // 必須對「每一列 (row)」計算 Softmax！
    Eigen::MatrixXf apply_softmax(const Eigen::MatrixXf& scores) {
        // 1. 找出每一列的最大值 (維度會變成 (seq_len, 1) 的 Vector)
        Eigen::VectorXf row_max = scores.rowwise().maxCoeff();
        
        // 2. 減去列最大值 (數值穩定性：防溢位)
        Eigen::MatrixXf centered = scores.colwise() - row_max;
        
        // 3. 取 exp 指數函數 (在 Eigen 中，數學運算通常要轉成 .array() 才能做 element-wise 運算)
        Eigen::MatrixXf exp_scores = centered.array().exp();
        
        // 4. 計算每一列的總和
        Eigen::VectorXf row_sum = exp_scores.rowwise().sum();
        
        // 5. 每一列除以其總和，得到最終的機率分佈
        // 同理，這是一個廣播操作 (Broadcasting)，所以要用 colwise() / row_sum
        return exp_scores.array().colwise() / row_sum.array();
    }

    Eigen::MatrixXf forward(const Eigen::MatrixXf& x) {
        int seq_len = x.rows();
        int n_embd = x.cols(); // 應該等於 n_heads * head_dim

        // 1. 通過 c_attn 線性層得到合併的 Q, K, V 結果
        // qkv_out 的維度會是 (seq_len, 3 * n_embd)
        Eigen::MatrixXf qkv_out = c_attn.forward(x);

        // 2. 切割 Q, K, V
        // qkv_out 的前 1/3 是 Q，中間 1/3 是 K，最後 1/3 是 V
        // Eigen 的 block(起始 row, 起始 col, row 長度, col 長度) 最適合用來做這件事！
        Eigen::MatrixXf q = qkv_out.block(0, 0, seq_len, n_embd);
        Eigen::MatrixXf k = qkv_out.block(0, n_embd, seq_len, n_embd);
        Eigen::MatrixXf v = qkv_out.block(0, 2 * n_embd, seq_len, n_embd);

        // 準備一個用來存放最終結果的矩陣 (seq_len, n_embd)
        // 這是因為我們等一下要把各個 head 算完的結果拼接回原來的形狀
        Eigen::MatrixXf out_reshaped(seq_len, n_embd);

        // 3. Multi-Head Attention (多頭注意力) 計算
        // 迴圈跑過所有的 head，分別計算並把結果填回 out_reshaped
        for (int h = 0; h < n_heads; ++h) {
            // 這個 head 的資料起始行數
            int start_col = h * head_dim;

            // (a) 取出這個 head 專屬的 q_h, k_h, v_h (維度都是：seq_len x head_dim)
            Eigen::MatrixXf q_h = q.block(0, start_col, seq_len, head_dim);
            Eigen::MatrixXf k_h = k.block(0, start_col, seq_len, head_dim);
            Eigen::MatrixXf v_h = v.block(0, start_col, seq_len, head_dim);

            // (b) 計算 Attention Score: (q_h * k_h^T) / sqrt(head_dim)
            // 這裡直接使用 k_h.transpose() 來做矩陣轉置
            // Q * K^T 出來的維度是 (seq_len, seq_len) 的方陣，代表任意兩個 seq 第 i, j 個位置的關聯分數
            Eigen::MatrixXf scores = (q_h * k_h.transpose()) / std::sqrt(static_cast<float>(head_dim));

            // (c) 加上 Causal Mask (遮罩)
            // 在 GPT 這類語言模型中，第 i 個字「不應該看見」第 i+1 之後的字 (未來的資訊)
            // 將上半三角 (不包含對角線) 設為一個非常小的數字 (如 -1e9)，這樣 Softmax 後就會變成 0 機率。
            for (int i = 0; i < seq_len; ++i) {
                for (int j = i + 1; j < seq_len; ++j) {
                    scores(i, j) = -1e9f;
                }
            }

            // (d) 通過剛才寫好的 Softmax 轉化為 0~1 之間的權重機率
            scores = apply_softmax(scores);

            // (e) 乘上 v_h 得到這個 head 加權過後的輸出
            // scores 的維度是 (seq_len, seq_len)，v_h 是 (seq_len, head_dim)
            // 矩陣相乘後得到的 head_out 維度就是 (seq_len, head_dim)
            Eigen::MatrixXf head_out = scores * v_h;

            // (f) 把算好的 head_out 塞回我們的 out_reshaped 矩陣中對應的 block 位置
            out_reshaped.block(0, start_col, seq_len, head_dim) = head_out;
        }

        // 4. 最後通過 c_proj 投影層並回傳。這會融合所有 head 的特徵！
        return c_proj.forward(out_reshaped);
    }
};

// 宣告一個全域或類別內的變數來存放所有的 Tensor，確保生命週期夠長
std::vector<char> global_byte_buffer;
std::unordered_map<std::string, Tensor> state_dict;

// =============================
// Module: Transformer Block
// =============================
struct Block {
    LayerNorm ln_1;
    SelfAttention attn;
    LayerNorm ln_2;
    
    // MLP 兩層
    Linear mlp_c_fc;
    Linear mlp_c_proj;

    Block(Tensor ln_1_w, Tensor ln_1_b,
          Tensor attn_c_attn_w, Tensor attn_c_attn_b, Tensor attn_c_proj_w, Tensor attn_c_proj_b,
          Tensor ln_2_w, Tensor ln_2_b,
          Tensor mlp_c_fc_w, Tensor mlp_c_fc_b, Tensor mlp_c_proj_w, Tensor mlp_c_proj_b,
          int n_heads, int n_embd)
        : ln_1(ln_1_w, ln_1_b),
          attn(attn_c_attn_w, attn_c_attn_b, attn_c_proj_w, attn_c_proj_b, n_heads, n_embd),
          ln_2(ln_2_w, ln_2_b),
          mlp_c_fc(mlp_c_fc_w, mlp_c_fc_b),
          mlp_c_proj(mlp_c_proj_w, mlp_c_proj_b) {}

    Eigen::MatrixXf forward(const Eigen::MatrixXf& x) {
        // 第一條殘差路徑 (Residual Connection): x = x + Attention(LayerNorm(x))
        Eigen::MatrixXf x_norm1 = ln_1.forward(x);
        Eigen::MatrixXf a = attn.forward(x_norm1);
        Eigen::MatrixXf x1 = x + a;

        // 第二條殘差路徑: x = x + MLP(LayerNorm(x))
        Eigen::MatrixXf x_norm2 = ln_2.forward(x1);
        // MLP 前向傳播: Fc -> GELU -> Proj
        Eigen::MatrixXf m = mlp_c_proj.forward(gelu(mlp_c_fc.forward(x_norm2)));
        Eigen::MatrixXf x2 = x1 + m;

        return x2;
    }
};

// =============================
// Module: GPT Model 本體
// =============================
struct GPT {
    Tensor wte; // 詞嵌入 (Token Embedding)
    Tensor wpe; // 位置嵌入 (Positional Embedding)
    std::vector<Block> h; // 多個 Transformer 區塊
    LayerNorm ln_f; // 最終的 LayerNorm

    int n_heads;
    int n_layer;
    int n_embd;

    GPT(int n_layer, int n_heads, int n_embd) 
        : n_heads(n_heads), n_layer(n_layer), n_embd(n_embd),
          // 這裡由於 state_dict 是全域變數，我們可以在初始化這裡抓取
          wte(state_dict["wte.weight"]),
          wpe(state_dict["wpe.weight"]),
          ln_f(state_dict["ln_f.weight"], state_dict["ln_f.bias"]) 
    {
        // 抓取所有的 12 層 Block
        for (int i = 0; i < n_layer; ++i) {
            std::string prefix = "h." + std::to_string(i) + ".";
            h.emplace_back(
                state_dict[prefix + "ln_1.weight"], state_dict[prefix + "ln_1.bias"],
                state_dict[prefix + "attn.c_attn.weight"], state_dict[prefix + "attn.c_attn.bias"],
                state_dict[prefix + "attn.c_proj.weight"], state_dict[prefix + "attn.c_proj.bias"],
                state_dict[prefix + "ln_2.weight"], state_dict[prefix + "ln_2.bias"],
                state_dict[prefix + "mlp.c_fc.weight"], state_dict[prefix + "mlp.c_fc.bias"],
                state_dict[prefix + "mlp.c_proj.weight"], state_dict[prefix + "mlp.c_proj.bias"],
                n_heads, n_embd
            );
        }
    }

    // 將一串 Token ID (例如：[15496, 11, 314]) 轉換成 logits 輸出
    Eigen::MatrixXf forward(const std::vector<int>& tokens) {
        int seq_len = tokens.size();
        
        // 準備初始的 x 矩陣 (seq_len, n_embd)
        Eigen::MatrixXf x(seq_len, n_embd);

        // --- 1. 嵌入層查表 (Embedding Lookup) ---
        for (int i = 0; i < seq_len; ++i) {
            int token_id = tokens[i];
            
            // 從這兩張表 (Word 和 Position) 中抓取對應的 vector 相加
            // wte 形狀是 (50257, 768)
            // wpe 形狀是 (1024, 768)
            Eigen::VectorXf token_emb = wte.map().row(token_id);
            Eigen::VectorXf pos_emb = wpe.map().row(i);
            
            x.row(i) = token_emb + pos_emb;
        }

        // --- 2. 依次通過所有 Transformer Block ---
        for (int i = 0; i < n_layer; ++i) {
            x = h[i].forward(x);
        }

        // --- 3. 經過最終的 LayerNorm ---
        x = ln_f.forward(x);

        // --- 4. 輸出語言模型 Logits ---
        // GPT-2 的最後運算非常巧妙：它把 lm_head 的權重「借用」了 wte (Word Token Embedding) !
        // 數學上： logits = x @ wte^T
        // 這裡 x 是 (seq_len, 768)，wte.transpose() 是 (768, 50257) 
        // 出來的 logits 會是 (seq_len, 50257)
        Eigen::MatrixXf logits = x * wte.map().transpose();

        return logits;
    }
};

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
    std::cout << "\nBuilding GPT-2 model..." << std::endl;
    GPT model(12, 12, 768); // 12層, 12個head, 768維度
    std::cout << "[Test] GPT model created successfully!\n";

    // 模擬一個手寫的 Token 陣列： "Hello World"
    std::vector<int> dummy_tokens = {15496, 2159};
    std::cout << "Running Forward Pass for 2 tokens...\n";
    Eigen::MatrixXf logits = model.forward(dummy_tokens);
    
    std::cout << "Logits shape: " << logits.rows() << "x" << logits.cols() << "\n";
    std::cout << "Top-left 2x3 logits:\n" << logits.block(0, 0, 2, 3) << "\n";
    
    std::cout << "\nStep 5 Finished! We have a working GPT-2 forward pass.\n";
    
    return 0;
}