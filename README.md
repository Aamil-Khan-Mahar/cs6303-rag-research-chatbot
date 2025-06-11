# Research Chatbot

This project implements a conversational research assistant using Streamlit, LangChain, Pinecone, and HuggingFace. It enables users to upload PDF documents, perform semantic search, and chat with the content through a large language model (LLM) interface.

## Features

- Upload and process PDF documents
- Split documents into chunks for semantic indexing
- Store embeddings in a Pinecone vector database
- Query documents using a HuggingFace-hosted language model
- Wikipedia retrieval fallback for external context
- Maintains conversation history using buffer memory

## Technologies Used

- Python
- Streamlit
- LangChain
- Pinecone
- HuggingFace Transformers and Endpoints
- dotenv
- PyMuPDF for PDF loading
