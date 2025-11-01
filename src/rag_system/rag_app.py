"""RAGアプリケーションのメインモジュール"""

from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import os

from .document_loader import DocumentLoader
from .vector_store import VectorStore
from .rag_engine import RAGEngine


class RAGApplication:
    """汎用的なRAGアプリケーションクラス"""

    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_openai_embeddings: bool = False,
        llm_model: str = "gpt-3.5-turbo",
        use_openai_llm: bool = True,
        temperature: float = 0.0,
        openai_api_key: Optional[str] = None,
        huggingface_api_key: Optional[str] = None
    ):
        """
        RAGアプリケーションの初期化

        Args:
            persist_directory: ベクトルDBの保存先
            chunk_size: テキストチャンクサイズ
            chunk_overlap: チャンク間のオーバーラップ
            embedding_model: 埋め込みモデル名
            use_openai_embeddings: OpenAI埋め込みを使用するか
            llm_model: LLMモデル名
            use_openai_llm: OpenAI LLMを使用するか
            temperature: LLMの温度パラメータ
            openai_api_key: OpenAI APIキー
            huggingface_api_key: HuggingFace APIキー
        """
        # ドキュメントローダーの初期化
        self.document_loader = DocumentLoader(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        # ベクトルストアの初期化
        self.vector_store = VectorStore(
            persist_directory=persist_directory,
            embedding_model=embedding_model,
            use_openai_embeddings=use_openai_embeddings,
            openai_api_key=openai_api_key
        )

        # RAGエンジンの初期化
        self.rag_engine: Optional[RAGEngine] = None
        self.llm_model = llm_model
        self.use_openai_llm = use_openai_llm
        self.temperature = temperature
        self.openai_api_key = openai_api_key
        self.huggingface_api_key = huggingface_api_key

    def ingest_file(self, file_path: Union[str, Path]) -> None:
        """
        単一ファイルを読み込んでベクトルストアに追加

        Args:
            file_path: ファイルパス
        """
        print(f"\n=== ファイルの読み込み: {file_path} ===")
        documents = self.document_loader.load_file(file_path)

        if not self.vector_store.vectorstore:
            print("\n=== ベクトルストアの作成 ===")
            self.vector_store.create_vectorstore(documents)
        else:
            print("\n=== ドキュメントの追加 ===")
            self.vector_store.add_documents(documents)

    def ingest_directory(
        self,
        directory_path: Union[str, Path],
        recursive: bool = True
    ) -> None:
        """
        ディレクトリ内のファイルを読み込んでベクトルストアに追加

        Args:
            directory_path: ディレクトリパス
            recursive: 再帰的に読み込むか
        """
        print(f"\n=== ディレクトリの読み込み: {directory_path} ===")
        documents = self.document_loader.load_directory(directory_path, recursive)

        if not documents:
            print("読み込めるドキュメントがありませんでした")
            return

        if not self.vector_store.vectorstore:
            print("\n=== ベクトルストアの作成 ===")
            self.vector_store.create_vectorstore(documents)
        else:
            print("\n=== ドキュメントの追加 ===")
            self.vector_store.add_documents(documents)

    def ingest_multiple_files(self, file_paths: List[Union[str, Path]]) -> None:
        """
        複数のファイルを読み込んでベクトルストアに追加

        Args:
            file_paths: ファイルパスのリスト
        """
        print(f"\n=== 複数ファイルの読み込み ({len(file_paths)}ファイル) ===")
        documents = self.document_loader.load_multiple_files(file_paths)

        if not documents:
            print("読み込めるドキュメントがありませんでした")
            return

        if not self.vector_store.vectorstore:
            print("\n=== ベクトルストアの作成 ===")
            self.vector_store.create_vectorstore(documents)
        else:
            print("\n=== ドキュメントの追加 ===")
            self.vector_store.add_documents(documents)

    def load_existing_vectorstore(self) -> None:
        """既存のベクトルストアを読み込む"""
        print("\n=== 既存のベクトルストアを読み込み ===")
        self.vector_store.load_vectorstore()

    def setup_rag(
        self,
        chain_type: str = "stuff",
        retrieval_k: int = 4,
        custom_prompt: Optional[str] = None
    ) -> None:
        """
        RAGエンジンをセットアップ

        Args:
            chain_type: チェーンタイプ
            retrieval_k: 検索で取得する文書数
            custom_prompt: カスタムプロンプト
        """
        if not self.vector_store.vectorstore:
            raise ValueError(
                "ベクトルストアが初期化されていません。"
                "先にingest_*メソッドかload_existing_vectorstoreを実行してください"
            )

        print("\n=== RAGエンジンのセットアップ ===")

        self.rag_engine = RAGEngine(
            vector_store=self.vector_store,
            model_name=self.llm_model,
            temperature=self.temperature,
            use_openai=self.use_openai_llm,
            openai_api_key=self.openai_api_key,
            huggingface_api_key=self.huggingface_api_key,
            custom_prompt=custom_prompt
        )

        self.rag_engine.setup_qa_chain(
            chain_type=chain_type,
            search_kwargs={"k": retrieval_k}
        )

        print("RAGエンジンのセットアップが完了しました")

    def query(
        self,
        question: str,
        return_sources: bool = True
    ) -> Dict[str, Any]:
        """
        質問に対する回答を生成

        Args:
            question: 質問文
            return_sources: ソースを返すか

        Returns:
            回答とソース情報
        """
        if not self.rag_engine:
            raise ValueError("RAGエンジンが初期化されていません。先にsetup_ragを実行してください")

        return self.rag_engine.query(question, return_sources)

    def interactive_mode(self) -> None:
        """対話モードで実行"""
        if not self.rag_engine:
            raise ValueError("RAGエンジンが初期化されていません。先にsetup_ragを実行してください")

        print("\n" + "="*50)
        print("RAG対話モード")
        print("'exit'または'quit'で終了")
        print("="*50 + "\n")

        while True:
            try:
                question = input("\n質問: ").strip()

                if question.lower() in ['exit', 'quit', 'q']:
                    print("\n終了します...")
                    break

                if not question:
                    continue

                print("\n回答を生成中...")
                result = self.query(question)

                print(f"\n回答: {result['answer']}")

                if 'sources' in result and result['sources']:
                    print(f"\n参照元 ({len(result['sources'])}件):")
                    for i, source in enumerate(result['sources'], 1):
                        print(f"\n  [{i}] {source['metadata'].get('source', 'Unknown')}")
                        print(f"      {source['content'][:200]}...")

            except KeyboardInterrupt:
                print("\n\n終了します...")
                break
            except Exception as e:
                print(f"\nエラーが発生しました: {str(e)}")

    def search_documents(
        self,
        query: str,
        k: int = 4,
        with_scores: bool = False
    ) -> List[Dict[str, Any]]:
        """
        ドキュメント検索（LLMを使わない）

        Args:
            query: 検索クエリ
            k: 取得する文書数
            with_scores: スコアを含めるか

        Returns:
            検索結果のリスト
        """
        if not self.vector_store.vectorstore:
            raise ValueError("ベクトルストアが初期化されていません")

        if with_scores:
            results = self.vector_store.similarity_search_with_score(query, k=k)
            return [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score
                }
                for doc, score in results
            ]
        else:
            results = self.vector_store.similarity_search(query, k=k)
            return [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata
                }
                for doc in results
            ]
