import sys
import tiktoken

# 載入 GPT-2 對應的 BPE Tokenizer
enc = tiktoken.get_encoding("gpt2")

if sys.argv[1] == "encode":
    # 從檔案讀取字串避免命令列字元跳脫問題
    with open("prompt.txt", "r", encoding="utf-8") as f:
        text = f.read()
    tokens = enc.encode(text, allowed_special="all")
    # 將輸出印成空白分隔的數字
    print(" ".join(map(str, tokens)))

elif sys.argv[1] == "decode":
    token = int(sys.argv[2])
    # 解碼成文字印出 (不換行)
    print(enc.decode([token]), end="")
