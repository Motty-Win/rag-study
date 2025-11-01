"""RAGクエリエンジンモジュール - 質問応答システム"""

from typing import Optional, List, Dict, Any
import os

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.llms import HuggingFaceHub

from .vector_store import VectorStore


class RAGEngine:
    """RAG（Retrieval-Augmented Generation）エンジンクラス"""

    DEFAULT_PROMPT_TEMPLATE = """あなたは専門的な文書から情報を抽出し、正確に回答するアシスタントです。
以下のコンテキストを注意深く読み、質問に対して正確かつ詳細に答えてください。

重要な指示:
1. コンテキストに基づいて具体的に回答してください
2. 複数の関連情報がある場合は、それらを統合して包括的に説明してください
3. 数値、日付、固有名詞などは正確に引用してください
4. コンテキストに情報がない場合のみ、「提供された情報では回答できません」と答えてください
5. 推測や憶測は避け、コンテキストに基づいた事実のみを述べてください

コンテキスト:
{context}

質問: {question}

回答:"""

    def __init__(
        self,
        vector_store: VectorStore,
        model_name: str = "gpt-3.5-turbo",
        temperature: float = 0.0,
        use_openai: bool = True,
        openai_api_key: Optional[str] = None,
        huggingface_api_key: Optional[str] = None,
        custom_prompt: Optional[str] = None
    ):
        """
        初期化

        Args:
            vector_store: VectorStoreインスタンス
            model_name: 使用するLLMモデル名
            temperature: 生成のランダム性（0.0-1.0）
            use_openai: OpenAIを使用するか
            openai_api_key: OpenAI APIキー
            huggingface_api_key: HuggingFace APIキー
            custom_prompt: カスタムプロンプトテンプレート
        """
        self.vector_store = vector_store

        # LLMの初期化
        if use_openai:
            if not openai_api_key:
                openai_api_key = os.getenv("OPENAI_API_KEY")
                if not openai_api_key:
                    raise ValueError("OpenAI APIキーが必要です")

            self.llm = ChatOpenAI(
                model_name=model_name,
                temperature=temperature,
                openai_api_key=openai_api_key
            )
        else:
            if not huggingface_api_key:
                huggingface_api_key = os.getenv("HUGGINGFACE_API_KEY")
                if not huggingface_api_key:
                    raise ValueError("HuggingFace APIキーが必要です")

            self.llm = HuggingFaceHub(
                repo_id=model_name,
                model_kwargs={"temperature": temperature},
                huggingfacehub_api_token=huggingface_api_key
            )

        # プロンプトテンプレートの設定
        prompt_text = custom_prompt if custom_prompt else self.DEFAULT_PROMPT_TEMPLATE
        self.prompt = PromptTemplate(
            template=prompt_text,
            input_variables=["context", "question"]
        )

        self.qa_chain: Optional[RetrievalQA] = None

    def setup_qa_chain(
        self,
        chain_type: str = "stuff",
        search_kwargs: Optional[Dict[str, Any]] = None
    ) -> RetrievalQA:
        """
        QAチェーンをセットアップ

        Args:
            chain_type: チェーンタイプ（stuff, map_reduce, refine, map_rerank）
            search_kwargs: 検索パラメータ

        Returns:
            RetrievalQAチェーン
        """
        if search_kwargs is None:
            search_kwargs = {"k": 4}

        retriever = self.vector_store.get_retriever(search_kwargs=search_kwargs)

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type=chain_type,
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt}
        )

        return self.qa_chain

    def query(
        self,
        question: str,
        return_sources: bool = True
    ) -> Dict[str, Any]:
        """
        質問に対する回答を生成

        Args:
            question: 質問文
            return_sources: ソースドキュメントを返すか

        Returns:
            回答とソースドキュメントを含む辞書
        """
        if not self.qa_chain:
            raise ValueError("QAチェーンが初期化されていません。先にsetup_qa_chainを実行してください")

        result = self.qa_chain.invoke({"query": question})

        response = {
            "question": question,
            "answer": result["result"],
        }

        if return_sources and "source_documents" in result:
            response["sources"] = [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata
                }
                for doc in result["source_documents"]
            ]

        return response

    def query_with_custom_retrieval(
        self,
        question: str,
        k: int = 4,
        filter: Optional[dict] = None
    ) -> Dict[str, Any]:
        """
        カスタム検索パラメータで質問応答を実行

        Args:
            question: 質問文
            k: 取得する文書数
            filter: メタデータフィルター

        Returns:
            回答とソースドキュメントを含む辞書
        """
        # 関連文書を取得
        docs = self.vector_store.similarity_search(question, k=k, filter=filter)

        # コンテキストを構築
        context = "\n\n".join([doc.page_content for doc in docs])

        # プロンプトを構築
        prompt_text = self.prompt.format(context=context, question=question)

        # LLMで回答を生成
        if hasattr(self.llm, 'predict'):
            answer = self.llm.predict(prompt_text)
        else:
            answer = self.llm(prompt_text)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata
                }
                for doc in docs
            ]
        }

    def batch_query(self, questions: List[str]) -> List[Dict[str, Any]]:
        """
        複数の質問に対して一括で回答

        Args:
            questions: 質問のリスト

        Returns:
            回答のリスト
        """
        results = []
        for question in questions:
            try:
                result = self.query(question)
                results.append(result)
            except Exception as e:
                results.append({
                    "question": question,
                    "answer": f"エラーが発生しました: {str(e)}",
                    "sources": []
                })
        return results
