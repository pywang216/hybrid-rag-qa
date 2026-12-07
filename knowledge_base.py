import os
import config_data as config
from datetime import datetime
import hashlib
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from data_preparation import prepare_documents
#检查传入的md5字符串是否已经被处理过
def check_md5(md5_str:str):
    """False:没有处理过这个md5
        True:已经处理过这个md5"""
    if not os.path.exists(config.md5_path):
        open(config.md5_path,"w",encoding = "utf-8").close()
        return False
    else:
        for line in open(config.md5_path,"r",encoding = "utf-8").readlines():
            line = line.strip()     #处理字符串前后的空格和回车
            if line == md5_str:
                return True
        return False
#将传入的md5字符串，记录到文件内保存
def save_md5(md5_str:str):
    with open(config.md5_path,"a",encoding = "utf-8") as f:
        f.write(md5_str+ '\n')

#将传入的字符串转为md5字符串
def get_string_md5(input_str:str,encoding = "utf-8"):
    #将字符串转换为bytes字符数组
    str_bytes = input_str.encode(encoding = encoding)
    #创建MD5对象
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)   #更新内容（传入即将要转换的字节数组）
    md5_hex = md5_obj.hexdigest()    #得到md5的十六进制字符串

    return md5_hex


class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(config.persist_directory,exist_ok = True)   #如果文件夹不存在则创建，如果存在则跳过
        # 向量存储的实例 Chroma向量库对象
        self.chroma = Chroma(
            collection_name=config.collection_name,    #数据库表名
            embedding_function=OpenAIEmbeddings(
                model = config.embedding_model_name,
                base_url=config.base_url,
                check_embedding_ctx_length=False,
                chunk_size=10,
            ),
            persist_directory=config.persist_directory,     #数据库本地文件夹
        )


    def upload_by_str(self,data:str,filename:str,version:str=""):
        """将传入的字符串进行向量化，并存储到向量数据库中"""
        # 1. 清洗、分块、补充来源信息
        knowledge_chunks = prepare_documents(data, filename)

        if not knowledge_chunks:
            return "跳过：文件没有可入库的有效文本"
        #先得到传入字符串的md5值
        version = version.strip()
        md5_hex = get_string_md5(data)

        if version:
            md5_hex = f"{version}:{md5_hex}"
        if check_md5(md5_hex):
            return "跳过，内容已经存在知识库中"

        #
        metadata = {
            "source":filename,
            "create_time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),#2025-01-01 10:00
        }

        if version:
            metadata['version'] = version

        for chunk in knowledge_chunks:
            chunk.metadata.update(metadata)

        self.chroma.add_documents(knowledge_chunks)

        #
        save_md5(md5_hex)

        return (
            f"[成功]内容已经载入向量库，"
            f"共 {len(knowledge_chunks)} 个文本块"
        )

if __name__ == '__main__':
    service = KnowledgeBaseService()
    r = service.upload_by_str("周杰轮","testfile")
    print(r)
