CXX = g++
# 加入 -I./lib 讓編譯器能在 lib 資料夾裡面找到 json.hpp
CXXFLAGS = -std=c++17 -O3 -Wall -I./lib/eigen-3.4.0 -I./lib

BIN_DIR = bin
LIB_DIR = lib

TARGET = $(BIN_DIR)/main
SRC = main.cpp

$(TARGET): $(SRC) $(LIB_DIR)/eigen-3.4.0 $(LIB_DIR)/json.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

# 建立 bin 目錄
$(BIN_DIR):
	mkdir -p $(BIN_DIR)

# 建立 lib 目錄
$(LIB_DIR):
	mkdir -p $(LIB_DIR)

$(LIB_DIR)/eigen-3.4.0: | $(LIB_DIR)
	@echo "Downloading Eigen 3.4.0..."
	wget -qO- https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz | tar xz -C $(LIB_DIR)

$(LIB_DIR)/json.hpp: | $(LIB_DIR)
	@echo "Downloading nlohmann/json (json.hpp)..."
	wget -qO $(LIB_DIR)/json.hpp https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp

gpt2-weights:
	@if [ ! -f gpt2.safetensors ]; then \
		echo "Downloading gpt2 weights..."; \
		curl -JL https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors -o gpt2.safetensors; \
	else \
		echo "gpt2.safetensors already exists."; \
	fi

clean:
	rm -rf $(BIN_DIR)
