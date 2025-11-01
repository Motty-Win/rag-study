"""ベクトルストアモジュール - ドキュメントの埋め込みと保存"""

from pathlib import Path
from typing import List, Optional, Union

from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings


class VectorStore:
    """汎用的なベクトルストアクラス"""

    def __init__(
        self,
        persist_directory: Union[str, Path] = "./chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_openai_embeddings: bool = False,
        openai_api_key: Optional[str] = None
    ):
        """
        初期化

        Args:
            persist_directory: ベクトルDBの保存先ディレクトリ
            embedding_model: 埋め込みモデル名（HuggingFace）
            use_openai_embeddings: OpenAIの埋め込みを使用するか
            openai_api_key: OpenAI APIキー
        """
        self.persist_directory = str(persist_directory)

        # 埋め込みモデルの初期化
        if use_openai_embeddings:
            if not openai_api_key:
                raise ValueError("OpenAI埋め込みを使用する場合はAPIキーが必要です")
            self.embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        else:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={'device': 'cpu'}
            )

        self.vectorstore: Optional[Chroma] = None

    def create_vectorstore(self, documents: List[Document], batch_size: int = 100) -> Chroma:
        """
        ドキュメントからベクトルストアを作成

        Args:
            documents: ドキュメントのリスト
            batch_size: バッチサイズ（デフォルト: 100）

        Returns:
            Chromaベクトルストア
        """
        if not documents:
            raise ValueError("ドキュメントが空です")

        print(f"ベクトルストアを作成中... ({len(documents)} documents)")

        # 最初のバッチでベクトルストアを作成
        first_batch = documents[:batch_size]
        self.vectorstore = Chroma.from_documents(
            documents=first_batch,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        print(f"  初期バッチ処理完了: {len(first_batch)} documents")

        # 残りのドキュメントをバッチで追加
        for i in range(batch_size, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            self.vectorstore.add_documents(batch)
            print(f"  バッチ処理完了: {i + len(batch)}/{len(documents)} documents")

        print("ベクトルストアの作成が完了しました")
        return self.vectorstore

    def add_documents(self, documents: List[Document]) -> None:
        """
        既存のベクトルストアにドキュメントを追加

        Args:
            documents: 追加するドキュメントのリスト
        """
        if not self.vectorstore:
            raise ValueError("ベクトルストアが初期化されていません。先にcreate_vectorstoreを実行してください")

        if not documents:
            print("追加するドキュメントがありません")
            return

        print(f"ドキュメントを追加中... ({len(documents)} documents)")
        self.vectorstore.add_documents(documents)
        print("ドキュメントの追加が完了しました")

    def load_vectorstore(self) -> Chroma:
        """
        既存のベクトルストアを読み込む

        Returns:
            Chromaベクトルストア
        """
        persist_path = Path(self.persist_directory)

        if not persist_path.exists():
            raise ValueError(
                f"ベクトルストアが見つかりません: {self.persist_directory}\n"
                "先にcreate_vectorstoreでベクトルストアを作成してください"
            )

        print(f"ベクトルストアを読み込み中: {self.persist_directory}")

        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )

        print("ベクトルストアの読み込みが完了しました")
        return self.vectorstore

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None
    ) -> List[Document]:
        """
        類似度検索を実行

        Args:
            query: 検索クエリ
            k: 取得する文書数
            filter: メタデータフィルター

        Returns:
            関連ドキュメントのリスト
        """
        if not self.vectorstore:
            raise ValueError("ベクトルストアが初期化されていません")

        return self.vectorstore.similarity_search(query, k=k, filter=filter)

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None
    ) -> List[tuple[Document, float]]:
        """
        スコア付き類似度検索を実行

        Args:
            query: 検索クエリ
            k: 取得する文書数
            filter: メタデータフィルター

        Returns:
            (ドキュメント, スコア)のタプルのリスト
        """
        if not self.vectorstore:
            raise ValueError("ベクトルストアが初期化されていません")

        return self.vectorstore.similarity_search_with_score(query, k=k, filter=filter)

    def delete_collection(self) -> None:
        """ベクトルストアを削除"""
        if self.vectorstore:
            self.vectorstore.delete_collection()
            self.vectorstore = None
            print("ベクトルストアを削除しました")

    def get_retriever(self, search_kwargs: Optional[dict] = None):
        """
        Retrieverを取得（LangChainとの統合用）

        Args:
            search_kwargs: 検索パラメータ（例: {"k": 4}）

        Returns:
            VectorStoreRetriever
        """
        if not self.vectorstore:
            raise ValueError("ベクトルストアが初期化されていません")

        if search_kwargs is None:
            search_kwargs = {"k": 4}

        return self.vectorstore.as_retriever(search_kwargs=search_kwargs)
