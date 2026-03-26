import numpy as np, os, openai, sys, chardet
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, abort
from pypinyin import lazy_pinyin
from werkzeug.utils import secure_filename 
from langchain.document_loaders import TextLoader, PyPDFLoader
from langchain.document_loaders import UnstructuredExcelLoader
from langchain.document_loaders import Docx2txtLoader
from langchain.document_loaders import UnstructuredPowerPointLoader
from langchain.text_splitter import  RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain_openai import AzureChatOpenAI
from langchain_openai import AzureOpenAIEmbeddings
from datetime import datetime

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/"  # 設定上傳的檔案要存放的資料夾

# 設定 Azure OpenAI 的連線環境變數
os.environ["OPENAI_API_TYPE"] = "azure"
os.environ["AZURE_OPENAI_ENDPOINT"] = ""  # 你的連結
os.environ["AZURE_OPENAI_API_KEY"] = ""   # 你的金鑰
os.environ["OPENAI_API_VERSION"] = ""   # 你的版本 2024-12-01-preview

openai.api_type = "azure"
openai.api_base = os.getenv('AZURE_OPENAI_ENDPOINT')
openai.api_key = os.getenv("AZURE_OPENAI_API_KEY")
openai.api_version = os.getenv('OPENAI_API_VERSION')

llm = AzureChatOpenAI(temperature=0, deployment_name="gpt-4o")
       
class ClsLLM:
  def __init__(self, vectorstore, history, filename):
    self.vectorstore = vectorstore
    self.history = history
    self.filename= filename
    
MyLLM =  ClsLLM(None, [], None)

def when():
    now = datetime.now()
    date_time = now.strftime("%m/%d/%Y, %H:%M:%S")
    return(date_time)

@app.route('/')
def index():
   print('Request for index page received')
   return render_template('index.html')

# 處理文件上傳與向量化
@app.route('/keras', methods=['POST'])
def keras():
   try:
        name = request.files['file']
        print(name)
        if name:
            f = request.files['file']

            filename = secure_filename(''.join(lazy_pinyin(f.filename)))

            f.save(app.config['UPLOAD_FOLDER'] + filename)
                
            full_filename = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            print('Request for Image Detect page received with name=%s' % name)

            # 根據副檔名使用不同的文件讀取器
            file_path = full_filename
            if file_path.endswith(".pdf"):  
                loader = PyPDFLoader(file_path)
            elif file_path.endswith(".xls") or file_path.endswith(".xlsx"):
                loader = UnstructuredExcelLoader(file_path, mode="elements")
            elif file_path.endswith(".doc") or file_path.endswith(".docx"):
                loader = Docx2txtLoader(file_path)
            elif file_path.endswith(".ppt") or file_path.endswith(".pptx"):
                loader = UnstructuredPowerPointLoader(file_path)
            else:
                with open(file_path, 'rb') as rawdata:
                    result = chardet.detect(rawdata.read())['encoding']
                print('encoding ', result)
                loader = TextLoader(file_path,  encoding = result)
                
            with open('/home/openfile.txt', mode = 'a+') as ff:
                ff.write( 'in else '+ file_path + "\n")
                ff.write( when() + '\n')
                ff.write("-" * 50 + "\n")

            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
            texts = loader.load_and_split(splitter)      
            embeddings = AzureOpenAIEmbeddings(model = "text-embedding-3-large", chunk_size = 16)
            vectorstore = FAISS.from_documents(texts, embeddings)
            
            MyLLM.vectorstore = vectorstore
            MyLLM.filename = f.filename
            return render_template("contentllm.html", user_file = MyLLM.filename , user_ans = '.......Chat History.......', user_history = None)
        else:
            print('Request for hello page received with no name or blank name -- redirecting')
            return redirect(url_for('index'))
   except Exception as e:
        with open('/home/keraserror.txt', mode = 'a+') as ff:
           ff.write(str(e) + "\n")
           ff.write(when() + "\n")
           ff.write("-" * 50 + "\n")

# 處理使用者問答
@app.route('/langchain', methods=['POST'])
def langchain():    
        
    history = request.form.get('history')
    checked = "checked" if history!=None else None    
    pre_ans = request.form.get('complete')
  
    vectorstore = MyLLM.vectorstore
    chat_history = MyLLM.history
    filename = MyLLM.filename
    
    qa = ConversationalRetrievalChain.from_llm(llm = llm, retriever = vectorstore.as_retriever())
    query = request.form.get('question')
    
    if query:
        
        result = qa({"question": query, 'chat_history': chat_history })
  
        ans = 'Your Question: ' + result['question'] + '\n'*2 +\
              'AI Answer: ' + result['answer'] + '\n'*2 +\
              'Completed At: ' + when() + '.' * 10 + '\n'

        if history:
           MyLLM.history.append( (query, result['answer']) )
        else:
           MyLLM.history = []           
        
        print('query: ' + query + '\n' + ' ans: ' + result['answer'] + '\n')
        return render_template("contentllm.html", user_file = filename, user_ans = ans + '\n' +pre_ans, user_checked = checked)  
    else:
       print('Request for contentllm.html page received with no question -- redirecting')
       return render_template("contentllm.html", user_file = filename, user_ans = ('...Chat History...' if pre_ans=='...Chat History...' else pre_ans), user_checked = checked)
       
if __name__ == '__main__':
    app.run()