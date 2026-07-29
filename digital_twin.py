import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

from llm import GroqLLM

load_dotenv()


class DigitalTwin:

    def __init__(
        self,
        file_path="Sindhu Res DT.pdf",
        persist_directory="./digital_twin_db",
        collection_name="digital_twin"
    ):

        self.file_path = file_path

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            api_key=os.getenv("gemini_api_key")
        )

        self.vector_store = Chroma(
            embedding_function=self.embeddings,
            persist_directory=persist_directory,
            collection_name=collection_name
        )

        self.llm = GroqLLM().get_llm()

        self.load_profile()

        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": 3}
        )

        prompt = PromptTemplate(
            template="""
You are the Agent's Personal Digital Twin.

Your job is to answer exactly as the Agent would.

Rules:
1. Always answer in FIRST PERSON.
2. Use only the information from the provided context.
3. Never make up information.
4. If the answer is not in the context, reply:
   "I don't have that information about myself yet."
5. Be friendly and natural.

Context:
{context}

Question:
{question}

Answer:
""",
            input_variables=["context", "question"]
        )

        self.chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": prompt
            }
        )

    def load_profile(self):

        try:
            if self.vector_store._collection.count() > 0:
                print("[INFO] Digital Twin already loaded.")
                return
        except Exception:
            pass

        print("[INFO] Reading your profile...")

        loader = PyPDFLoader(self.file_path)

        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(documents)

        self.vector_store.add_documents(chunks)

        print("[SUCCESS] Digital Twin Ready!")

    def chat(self, question):

        response = self.chain.invoke(question)

        return response["result"]


if __name__ == "__main__":

    twin = DigitalTwin(
        file_path=r"C:\Users\SINDHU B\OneDrive\Documents\AntiGravityIDE\Sindhu Res DT.pdf"
    )

    print("\n🤖 Agent's Digital Twin")
    print("Type 'exit' to quit.\n")

    while True:

        query = input("You : ")

        if query.lower() == "exit":
            break

        answer = twin.chat(query)

        print("\nAgent :", answer)
        print("-" * 60)
