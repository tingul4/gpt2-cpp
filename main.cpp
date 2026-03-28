#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>

#include "json.hpp"
using json = nlohmann::json;

#include <Eigen/Dense>

// 定義一個 RowMajor 的動態大小矩陣型別，對標 numpy array
typedef Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> MatrixXfRow;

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
    std::vector<char> byte_buffer(binary_data_size);
    file.read(byte_buffer.data(), binary_data_size);

    std::cout << "Successfully loaded " << binary_data_size / (1024*1024) << " MB of raw tensor data.\n";
    
    // 之後我們會根據 JSON 內的 "data_offsets" 屬性
    // 將 byte_buffer 切段，並載入到 Eigen 的 Matrix / Tensor 物件中
    // 試著讀取一個特定的權重，例如 "wte.weight" (Word Token Embeddings)
    std::string test_layer_name = "wte.weight";
    if (header.contains(test_layer_name)) {
        auto layer_info = header[test_layer_name];
        
        // 取得 shape 與 offset
        std::vector<int> shape = layer_info["shape"];
        std::vector<size_t> offsets = layer_info["data_offsets"];
        std::string dtype = layer_info["dtype"];
        
        std::cout << "Layer: " << test_layer_name << "\n";
        std::cout << "Shape: [" << shape[0] << ", " << shape[1] << "]\n";
        std::cout << "Dtype: " << dtype << "\n";
        
        // 如果是 F32，把 char buffer 轉換成 float pointer 並映射成 Eigen 矩陣
        if (dtype == "F32") {
            // 計算浮點陣列的起始指標
            float* data_ptr = reinterpret_cast<float*>(byte_buffer.data() + offsets[0]);
            
            // 使用 Zero-copy Map
            Eigen::Map<MatrixXfRow> weight_matrix(data_ptr, shape[0], shape[1]);
            
            // 印出前 3x3 個元素看看，這就像 python 裡的 print(wte.weight[:3, :3])
            std::cout << "First 3x3 elements:\n" << weight_matrix.block(0, 0, 3, 3) << "\n";
        }
    }
}

int main() {
    // 指向正確的路徑 (相對於 build 資料夾)
    std::string model_path = "../gpt2.safetensors"; 
    
    std::cout << "Loading Safetensors..." << std::endl;
    load_safetensors(model_path);
    
    return 0;
}