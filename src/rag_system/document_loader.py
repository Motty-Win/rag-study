"""ドキュメントローダーモジュール - 様々な形式のドキュメントを読み込む"""

from pathlib import Path
from typing import List, Union
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader,
)
from langchain.schema import Document


class DocumentLoader:
    """汎用的なドキュメントローダークラス"""

    SUPPORTED_EXTENSIONS = {
        '.pdf': PyPDFLoader,
        '.txt': TextLoader,
        '.md': TextLoader,
        '.docx': Docx2txtLoader,
    }

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        encoding: str = 'utf-8'
    ):
        """
        初期化

        Args:
            chunk_size: テキストチャンクのサイズ
            chunk_overlap: チャンク間のオーバーラップサイズ
            encoding: テキストファイルのエンコーディング
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = encoding
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    def load_file(self, file_path: Union[str, Path]) -> List[Document]:
        """
        単一ファイルを読み込む

        Args:
            file_path: ファイルパス

        Returns:
            ドキュメントのリスト
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"ファイルが見つかりません: {file_path}")

        extension = file_path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"サポートされていない形式です: {extension}\n"
                f"サポートされている形式: {', '.join(self.SUPPORTED_EXTENSIONS.keys())}"
            )

        loader_class = self.SUPPORTED_EXTENSIONS[extension]

        # TextLoaderの場合はエンコーディングを指定
        if loader_class == TextLoader:
            loader = loader_class(str(file_path), encoding=self.encoding)
        else:
            loader = loader_class(str(file_path))

        documents = loader.load()
        return self.text_splitter.split_documents(documents)

    def load_directory(
        self,
        directory_path: Union[str, Path],
        recursive: bool = True
    ) -> List[Document]:
        """
        ディレクトリ内の全ファイルを読み込む

        Args:
            directory_path: ディレクトリパス
            recursive: サブディレクトリも再帰的に読み込むか

        Returns:
            ドキュメントのリスト
        """
        directory_path = Path(directory_path)

        if not directory_path.exists() or not directory_path.is_dir():
            raise ValueError(f"ディレクトリが見つかりません: {directory_path}")

        all_documents = []

        if recursive:
            pattern = "**/*"
        else:
            pattern = "*"

        for file_path in directory_path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    documents = self.load_file(file_path)
                    all_documents.extend(documents)
                    print(f"読み込み完了: {file_path.name} ({len(documents)} chunks)")
                except Exception as e:
                    print(f"エラー ({file_path.name}): {str(e)}")

        return all_documents

    def load_multiple_files(self, file_paths: List[Union[str, Path]]) -> List[Document]:
        """
        複数のファイルを読み込む

        Args:
            file_paths: ファイルパスのリスト

        Returns:
            ドキュメントのリスト
        """
        all_documents = []

        for file_path in file_paths:
            try:
                documents = self.load_file(file_path)
                all_documents.extend(documents)
                print(f"読み込み完了: {Path(file_path).name} ({len(documents)} chunks)")
            except Exception as e:
                print(f"エラー ({Path(file_path).name}): {str(e)}")

        return all_documents
