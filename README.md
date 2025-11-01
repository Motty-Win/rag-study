# 汎用的なRAGシステム

Retrieval-Augmented Generation（RAG）を実装した汎用的な質問応答システムです。

## 特徴

- 📄 **複数ファイル形式対応**: PDF, TXT, DOCX, Markdownに対応
- 🔍 **高度な検索機能**: ベクトル類似度検索による関連文書の取得
- 🤖 **柔軟なLLM選択**: OpenAI GPTまたはHuggingFaceモデルを選択可能
- 💾 **永続化**: Chromaベクトルストアによるデータの永続化
- 🎯 **使いやすいAPI**: シンプルで直感的なインターフェース

## プロジェクト構成

```
rag-study/
├── src/
│   └── rag_system/
│       ├── __init__.py
│       ├── document_loader.py    # ドキュメント読み込み
│       ├── vector_store.py       # ベクトルストア管理
│       ├── rag_engine.py         # RAGエンジン
│       └── rag_app.py            # メインアプリケーション
├── data/                         # ドキュメント格納用
├── chroma_db/                    # ベクトルDB（自動生成）
├── main.py                       # エントリーポイント
├── requirements.txt              # 依存パッケージ
├── .env.example                  # 環境変数テンプレート
└── README.md
```

## セットアップ

### 1. 仮想環境の作成

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 2. パッケージのインストール

```bash
pip install -r requirements.txt
```

### 3. 環境変数の設定

`.env.example`を`.env`にコピーして、APIキーを設定します。

```bash
cp .env.example .env
```

`.env`ファイルを編集：

```bash
# OpenAIを使う場合
OPENAI_API_KEY=your_actual_api_key_here

# HuggingFaceを使う場合
HUGGINGFACE_API_KEY=your_actual_api_key_here
```

## 使い方

### 基本的な使い方

```python
from src.rag_system.rag_app import RAGApplication

# アプリケーションの初期化
app = RAGApplication(
    use_openai_embeddings=True,
    use_openai_llm=True,
    llm_model="gpt-3.5-turbo",
    openai_api_key="your_api_key"
)

# ドキュメントの読み込み
app.ingest_directory("./data")

# RAGエンジンのセットアップ
app.setup_rag(retrieval_k=4)

# 質問
result = app.query("質問内容は？")
print(result['answer'])
```

### メインスクリプトの実行

```bash
python main.py
```

## 主な機能

### 1. ドキュメントの読み込み

```python
# 単一ファイル
app.ingest_file("document.pdf")

# ディレクトリ全体
app.ingest_directory("./data", recursive=True)

# 複数ファイル
app.ingest_multiple_files(["file1.txt", "file2.pdf"])
```

### 2. 質問応答

```python
# 通常の質問
result = app.query("RAGとは何ですか？")
print(result['answer'])
print(result['sources'])  # 参照元情報

# 対話モード
app.interactive_mode()
```

### 3. 文書検索（LLMなし）

```python
# ベクトル検索のみ
results = app.search_documents("検索キーワード", k=5, with_scores=True)
for result in results:
    print(result['content'])
    print(result['score'])
```

### 4. カスタマイズ

```python
# カスタムプロンプト
custom_prompt = """
以下の情報を使って質問に答えてください。

情報: {context}
質問: {question}

回答:
"""

app.setup_rag(custom_prompt=custom_prompt)

# チャンクサイズの調整
app = RAGApplication(
    chunk_size=500,
    chunk_overlap=50
)

# 検索結果数の調整
app.setup_rag(retrieval_k=10)
```

## 対応ファイル形式

- `.pdf` - PDFドキュメント
- `.txt` - テキストファイル
- `.md` - Markdownファイル
- `.docx` - Microsoft Word文書

## 設定オプション

### RAGApplication初期化パラメータ

- `persist_directory`: ベクトルDBの保存先（デフォルト: `./chroma_db`）
- `chunk_size`: テキストチャンクサイズ（デフォルト: 1000）
- `chunk_overlap`: チャンク間のオーバーラップ（デフォルト: 200）
- `embedding_model`: 埋め込みモデル（デフォルト: `sentence-transformers/all-MiniLM-L6-v2`）
- `use_openai_embeddings`: OpenAI埋め込みを使用（デフォルト: False）
- `llm_model`: LLMモデル名（デフォルト: `gpt-3.5-turbo`）
- `use_openai_llm`: OpenAI LLMを使用（デフォルト: True）
- `temperature`: 生成のランダム性（デフォルト: 0.0）

### setup_ragパラメータ

- `chain_type`: チェーンタイプ（`stuff`, `map_reduce`, `refine`, `map_rerank`）
- `retrieval_k`: 検索で取得する文書数（デフォルト: 4）
- `custom_prompt`: カスタムプロンプトテンプレート

## HuggingFaceモデルを使う場合（無料）

OpenAI APIキーがない場合は、HuggingFaceの無料モデルを使用できます：

```python
app = RAGApplication(
    use_openai_embeddings=False,
    use_openai_llm=False,
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    llm_model="google/flan-t5-base",  # または他のHuggingFaceモデル
    huggingface_api_key="your_hf_api_key"
)
```

## トラブルシューティング

### エラー: "ベクトルストアが初期化されていません"

先に`ingest_*`メソッドまたは`load_existing_vectorstore()`を実行してください。

### エラー: "APIキーが必要です"

`.env`ファイルにAPIキーが正しく設定されているか確認してください。

### メモリ不足エラー

`chunk_size`を小さくするか、一度に処理するファイル数を減らしてください。

## ライセンス

MIT License

## 貢献

プルリクエストを歓迎します！

## 参考

- [LangChain Documentation](https://python.langchain.com/)
- [Chroma Documentation](https://docs.trychroma.com/)
- [OpenAI API](https://platform.openai.com/docs/)
