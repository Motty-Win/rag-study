"""RAGアプリケーションのメインエントリーポイント"""

import os
from pathlib import Path
from dotenv import load_dotenv

from src.rag_system.rag_app import RAGApplication


def main():
    """メイン関数"""
    # 環境変数の読み込み
    load_dotenv()

    # OpenAI APIキーの取得
    openai_api_key = os.getenv("OPENAI_API_KEY")

    # RAGアプリケーションの初期化
    app = RAGApplication(
        persist_directory="./chroma_db",
        chunk_size=800,  # 精度向上のため大きめに
        chunk_overlap=200,  # コンテキストの連続性を保つ
        # OpenAIを使う場合
        use_openai_embeddings=True,  # OpenAI埋め込みを使う場合True
        use_openai_llm=True,         # OpenAI LLMを使う場合True
        llm_model="gpt-4o-mini",  # より高性能なモデルに変更
        openai_api_key=openai_api_key,
        # HuggingFaceモデルを使う場合（無料）
        # use_openai_embeddings=False,
        # use_openai_llm=False,
        # embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        temperature=0.0
    )

    # 使用例1: ディレクトリから文書を読み込む
    # データディレクトリを作成
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)

    # サンプルテキストファイルを作成（実際のデータに置き換えてください）
    sample_file = data_dir / "sample.txt"
    if not sample_file.exists():
        sample_file.write_text(
            "RAG（Retrieval-Augmented Generation）は、"
            "大規模言語モデルと情報検索を組み合わせた手法です。\n"
            "外部の知識ベースから関連情報を取得し、その情報を基に回答を生成します。\n"
            "これにより、モデルの学習データに含まれていない最新の情報や"
            "専門的な知識についても回答できるようになります。",
            encoding="utf-8"
        )

    # 既存のベクトルストアがあれば読み込み、なければ作成
    vectorstore_path = Path("./chroma_db")
    if vectorstore_path.exists():
        print("既存のベクトルストアを読み込みます...")
        app.load_existing_vectorstore()
    else:
        print("新しいベクトルストアを作成します...")
        # ディレクトリから文書を読み込み
        app.ingest_directory(data_dir, recursive=True)

        # または単一ファイルを読み込み
        # app.ingest_file("./data/sample.txt")

        # または複数ファイルを読み込み
        # app.ingest_multiple_files(["./data/file1.txt", "./data/file2.pdf"])

    # RAGエンジンのセットアップ
    app.setup_rag(
        chain_type="stuff",
        retrieval_k=8  # より多くの文書を参照して精度向上
    )

    # 使用例2: 単一の質問
    print("\n" + "="*50)
    print("単一質問の例")
    print("="*50)

    question = "RAGとは何ですか？"
    result = app.query(question)
    print(f"\n質問: {result['question']}")
    print(f"回答: {result['answer']}")

    if 'sources' in result:
        print(f"\n参照元 ({len(result['sources'])}件):")
        for i, source in enumerate(result['sources'], 1):
            print(f"  [{i}] {source['content'][:100]}...")

    # 使用例3: 文書検索のみ（LLMを使わない）
    print("\n" + "="*50)
    print("文書検索の例（LLMなし）")
    print("="*50)

    search_results = app.search_documents("RAG", k=2, with_scores=True)
    for i, result in enumerate(search_results, 1):
        print(f"\n[{i}] スコア: {result.get('score', 'N/A')}")
        print(f"内容: {result['content'][:150]}...")

    # 使用例4: 対話モード
    print("\n" + "="*50)
    print("対話モードを開始しますか？ (y/n)")
    print("="*50)

    choice = input().strip().lower()
    if choice in ['y', 'yes']:
        app.interactive_mode()
    else:
        print("\n終了します。")


if __name__ == "__main__":
    main()
