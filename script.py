import streamlit as st
from dotenv import load_dotenv
import os
from langchain.schema import Document
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from uuid import uuid4
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.document_loaders import PyMuPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpoint
from langchain import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain.memory import ConversationBufferMemory
from langchain_core.runnables import RunnableLambda
from pinecone.exceptions import PineconeApiException
from langchain.retrievers import WikipediaRetriever

load_dotenv()


class ResearchChatbot:
    def __init__(self):
        # setting up PINECONE Vector Database
        self.pinecone_db = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index_name = "research-papers-llm"
        if self.index_name not in self.pinecone_db.list_indexes():
            try:
                self.pinecone_db.create_index(
                    name=self.index_name,
                    dimension=768,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1",
                    ),
                )
            except PineconeApiException as e:
                pass

        self.index = self.pinecone_db.Index(self.index_name)
        self.papers = []
        # setting up PINECONE Vector Store and Retrievers
        self.loader = PyMuPDFLoader
        self.text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=4)
        self.embeddings = HuggingFaceEmbeddings()
        self.vector_store = PineconeVectorStore(
            index=self.index, embedding=self.embeddings
        )
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": 2, "score_threshold": 0.5},
        )
        self.wikipedia_retriever = WikipediaRetriever()

        # setting up LLM and Memory
        self.LLM = HuggingFaceEndpoint(
            repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
            temperature=0.8,
            top_k=50,
            huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY"),
        )
        self.memory = ConversationBufferMemory()

        # setting up PROMPTS
        self.prompt_template_research = """
        You are an expert researcher answering questions about Large Language Models (LLMs). 
        Use the research papers provided below and previous memory (if available) to give an exact answer to the question. 
        Follow these instructions:
        - If the context or papers provided do not contain relevant information, respond with "I don't know."
        - If the question cannot be answered based on the provided documents, say "I don't know."
        - Do NOT make up answers or speculate. Only use the information available.
        - Do NOT make up another question up by yourself and then answer it.
        - Keep your answer concise and directly related to the question.


        BELOW IS THE RESEARCH CONTEXT AND MEMORY PROVIDE FOR REFERENCE
        Memory: {memory}
        Research Context: {context}
        
        BELOW IS THE QUESTION PROMPTED BY THE USER
        Question: {question}
        
        BELOW IS THE PROMPT FOR YOUR ANSWER DO NOT CHANGE THIS AND DO NOT ADD SPACES
        Answer:"""
        self.research_prompt = PromptTemplate(
            template=self.prompt_template_research,
            input_variables=["context", "question", "memory"],
        )
        self.prompt_template_general = """
        You are tasked with answering general questions. 
        Use the memory provided below to answer the question precisely. 
        - If you do not have enough information, respond with "I don't know."
        - Do not make up information or give speculative answers.
        - Do not make up questions by yourself.
        - Provide short, direct, and factual responses only.
        
        BELOW IS THE MEMORY PROVIDED FOR REFERENCE
        Memory: {memory}
        
        BELOW IS THE QUESTION PROMPTED BY THE USER
        Question: {question}
        
        BELOW IS THE PROMPT FOR YOUR ANSWER DO NOT CHANGE THIS AND DO NOT ADD SPACES
        Answer:"""
        self.general_prompt = PromptTemplate(
            template=self.prompt_template_general,
            input_variables=["question", "memory"],
        )
        self.prompt_template_wikipedia = """
        You are tasked with answering general knowledge questions based on Wikipedia information.
        Use the Wikipedia context below to answer the question precisely.
        - If there is no relevant information, respond with "I don't know."
        - Keep the answer short and factual.

        BELOW IS THE MEMORY AND WIKIPEDIA CONTEXT PROVIDED FOR REFERENCE
        Memory: {memory}
        Wikipedia Context: {context}
        
        BELOW IS THE QUESTION PROMPTED BY THE USER
        Question: {question}
        
        BELOW IS THE PROMPT FOR YOUR ANSWER DO NOT CHANGE THIS AND DO NOT ADD SPACES
        Answer:"""
        self.wikipedia_prompt = PromptTemplate(
            template=self.prompt_template_wikipedia,
            input_variables=["context", "question", "memory"],
        )

        # Cache Variable
        self.cache = {}

        # Pre-defining Chains
        self.research_chain = None
        self.general_chain = None
        self.wikipedia_chain = None
        self.classifier_chain = None
        self.full_chain = None

    def load_papers(self, filepath: str):
        """Load papers from a specified file or directory."""
        if filepath.endswith(".pdf"):
            documents = self.loader(filepath).load()
            paper_list = self.text_splitter.split_documents(documents)
            self.papers.extend(paper_list)
        else:
            for filename in os.listdir(filepath):
                if filename.endswith(".pdf"):
                    file = os.path.join(filepath, filename)
                    documents = self.loader(file).load()
                    paper_list = self.text_splitter.split_documents(documents)
                    self.papers.extend(paper_list)

    def store_papers(self):
        """Store loaded papers in Pinecone."""
        uuids = [str(uuid4()) for _ in range(len(self.papers))]
        self.vector_store.add_documents(documents=self.papers, uuids=uuids)

    def route(self, info):
        question_lower = info["question"].strip().lower()
        topic = info["topic"].strip().lower()
        if "research" in topic:
            answer = self.research_chain.invoke(info["question"])
            self.cache[question_lower] = answer
            self.memory.save_context({"input": info["question"]}, {"output": answer})
            return "research: " + answer
        elif "wikipedia" in topic:
            answer = self.wikipedia_chain.invoke(info["question"])
            self.cache[question_lower] = answer
            self.memory.save_context({"input": info["question"]}, {"output": answer})
            return "wikipedia: " + answer
        else:
            answer = self.general_chain.invoke(info["question"])
            self.cache[question_lower] = answer
            self.memory.save_context({"input": info["question"]}, {"output": answer})
            return "general: " + answer

    def generate(self, question):
        """Generate an answer based on the question."""

        def format_research_docs(docs):
            return "\n".join([f"{i+1}. {doc}" for i, doc in enumerate(docs)])

        # Define chains
        self.research_chain = (
            {
                "context": self.retriever | format_research_docs,
                "question": RunnablePassthrough(),
                "memory": lambda x: self.memory.load_memory_variables({})["history"],
            }
            | self.research_prompt
            | self.LLM
            | StrOutputParser()
        )

        self.general_chain = (
            {
                "question": RunnablePassthrough(),
                "memory": lambda x: self.memory.load_memory_variables({})["history"],
            }
            | self.general_prompt
            | self.LLM
            | StrOutputParser()
        )

        # Wikipedia chain
        self.wikipedia_chain = (
            {
                "context": self.wikipedia_retriever,
                "question": RunnablePassthrough(),
                "memory": lambda x: self.memory.load_memory_variables({})["history"],
            }
            | self.wikipedia_prompt
            | self.LLM
            | StrOutputParser()
        )

        self.classifier_chain = (
            PromptTemplate.from_template(
                """Classify the question into one of the following categories:
                - Research: The question requires detailed information that can be answered from research papers on Large Language Models (LLMs).
                - Wikipedia: The question directly asks for information from wikipedia.
                - General: The question does not require research papers and can be answered using memory or general knowledge.
                
                If the question fits into one of these categories, respond with one word: 'Wikipedia', 'Research', or 'General'. 
                
                BELOW IS THE QUESTION PROMPTED BY THE USER
                Question: {question}

                BELOW IS THE PROMPT FOR YOUR ANSWER DO NOT CHANGE THIS AND DO NOT ADD SPACES
                Classification:"""
            )
            | self.LLM
            | StrOutputParser()
        )

        # Full Chain Definition
        self.full_chain = {
            "topic": self.classifier_chain,
            "question": RunnablePassthrough(),
        } | RunnableLambda(self.route)

        question_lower = question.strip().lower()
        if question_lower in self.cache:
            return "cache: " + self.cache[question_lower]
        
        return self.full_chain.invoke(question)

bot = ResearchChatbot()
bot.load_papers("/Users/aamil_khaan/Desktop/CS 6303/CS6303_PA1/papers")
bot.store_papers()

st.set_page_config(page_title="Research Assistant Chatbot")
with st.sidebar:
    st.title('Research Assistant Chatbot')

# Function for generating LLM response
def generate_response(input):
    result = bot.generate(input)
    return result

# Store LLM generated responses
if "messages" not in st.session_state.keys():
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I am a research assistant chatbot. How can I help you today?"}]

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User-provided prompt
if input := st.chat_input():
    st.session_state.messages.append({"role": "user", "content": input})
    with st.chat_message("user"):
        st.write(input)

# Generate a new response if last message is not from assistant
if st.session_state.messages[-1]["role"] != "assistant":
    with st.chat_message("assistant"):
        with st.spinner("Working on it.."):
            response = generate_response(input) 
            st.write(response) 
    message = {"role": "assistant", "content": response}
    st.session_state.messages.append(message)