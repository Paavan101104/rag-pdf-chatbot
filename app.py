from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableLambda,RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
import streamlit as st
import os
import tempfile

load_dotenv()

st.title('RAG ChatGroq with History')
api_key=st.text_input('Enter the Groq API Key',type='password')



embed=HuggingFaceEmbeddings(model='sentence-transformers/all-MiniLM-L6-v2')
parser=StrOutputParser()
if api_key:
    model=ChatGroq(model='openai/gpt-oss-120b',temperature=0.8,api_key=api_key)
    uploaded_file=st.file_uploader('Upload your file:',type=['pdf','txt'])
    if uploaded_file is not None:
        suffix=os.path.splitext(uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_path=temp_file.name
            if suffix.lower()=='.pdf':
                loader=PyPDFLoader(temp_path)
            elif suffix.lower()=='.txt':
                loader=TextLoader(temp_path,encoding='utf-8')
            else:        
                st.warning('The uploaded file format is incorrect.. \n Retry :(')

        docs=loader.load()
        os.remove(temp_path)
        splitter=RecursiveCharacterTextSplitter(chunk_size=1500,chunk_overlap=500)
        chunks=splitter.split_documents(docs)
        vector_store=FAISS.from_documents(chunks,embedding=embed)
        retriever=vector_store.as_retriever(search_kwargs={'k':3})


        rag_prompt=ChatPromptTemplate([('system','''You are a helpful AI assistant.Answer the user's question using only the provided context.If the answer is not available in the context, say:"I don't know. I am extremely sorry."Do not make up information. Context: {context}'''),MessagesPlaceholder('chat_history'),('human','{question}')])



        def retrieve_context(inputs):
            input_query=inputs['question']
            response=retriever.invoke(input_query)

            context=' \n\n '.join(doc.page_content for doc in response)
            return context
        session_id=st.text_input('Enter your session id:')

        def chat_hist(session_id):
            if session_id not in st.session_state:
                st.session_state[session_id]=InMemoryChatMessageHistory()
            return st.session_state[session_id]

        rag_chain=RunnablePassthrough.assign(context=RunnableLambda(retrieve_context)) | rag_prompt | model | parser

        with_message_history=RunnableWithMessageHistory(rag_chain,chat_hist,input_messages_key='question',history_messages_key='chat_history')
        question=st.chat_input('Ask Questions regarding your document....')
        if question and session_id:
            response=with_message_history.invoke({'question':question},config={'configurable':{'session_id':session_id}})
            with st.chat_message('user'):
                st.write(question)
            with st.chat_message('assistant'):
                st.write(response)
else:
    st.write("Provide a Valid Api Key")
