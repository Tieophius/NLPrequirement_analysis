from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
import pandas as pd
import json
from datetime import datetime
import logging
from typing import List, Dict, Any
import uuid

from document_parser import DocumentParser
from ner_model import NERModel

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="智能需求分析系统",
    description="基于NLP的软件需求文档智能分析与建模系统",
    version="2.0"
)

# 创建必要目录
os.makedirs("uploads", exist_ok=True)
os.makedirs("exports", exist_ok=True)
os.makedirs("static", exist_ok=True)
os.makedirs("temp", exist_ok=True)

# 挂载静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")

# 初始化模板（如果需要）
templates = Jinja2Templates(directory="templates")

# 初始化组件
document_parser = DocumentParser()
ner_model = NERModel()

# 存储分析会话（简单内存存储，生产环境请用数据库）
analysis_sessions = {}


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """请求日志中间件"""
    start_time = datetime.now()
    response = await call_next(request)
    process_time = (datetime.now() - start_time).total_seconds()
    logger.info(f"{request.method} {request.url.path} - {response.status_code} - {process_time:.2f}s")
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理"""
    logger.error(f"全局异常: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"success": False, "detail": "服务器内部错误，请稍后重试"}
    )


@app.get("/")
async def main():
    """返回前端页面"""
    return FileResponse('static/index.html')


@app.get("/api/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "2.0"
    }


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """文件上传接口 - 修复版本"""
    session_id = str(uuid.uuid4())

    try:
        logger.info(f"开始处理文件: {file.filename}, 会话ID: {session_id}")

        # 检查文件格式
        if not any(file.filename.lower().endswith(fmt) for fmt in ['.txt', '.docx', '.pdf']):
            raise HTTPException(
                status_code=400,
                detail="不支持的文件格式，请上传 .txt, .docx 或 .pdf 文件"
            )

        # 检查文件大小（限制为10MB）
        file.file.seek(0, 2)  # 移动到文件末尾
        file_size = file.file.tell()
        file.file.seek(0)  # 重置文件指针

        if file_size > 10 * 1024 * 1024:  # 10MB
            raise HTTPException(status_code=400, detail="文件大小不能超过10MB")

        # 保存文件
        file_extension = os.path.splitext(file.filename)[1]
        safe_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{session_id}{file_extension}"
        file_path = f"uploads/{safe_filename}"

        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        logger.info(f"文件保存成功: {file_path}")

        # 解析文档
        text_content = document_parser.parse_document(file_path)
        logger.info(f"原始文本内容长度: {len(text_content)}")
        logger.info(f"原始文本预览: {text_content[:200]}...")

        if not text_content.strip():
            raise HTTPException(status_code=400, detail="文档内容为空或无法解析")

        sentences = document_parser.preprocess_text(text_content)
        logger.info(f"文档解析完成，共 {len(sentences)} 个句子")

        if sentences:
            logger.info(f"前3个句子: {sentences[:3]}")

        # 如果没有句子，尝试直接使用整个文本
        if not sentences and text_content.strip():
            logger.warning("句子分割失败，尝试使用整个文本作为单个句子")
            sentences = [text_content.strip()]

        # NLP分析
        analysis_results = ner_model.classify_requirements(sentences)
        logger.info(f"NLP分析完成，共 {len(analysis_results)} 个分析结果")

        # 构建完整的summary对象 - 确保所有字段都存在
        features = []
        roles = []

        for result in analysis_results:
            # 确保每个结果都有必要的字段
            if 'features' in result and result['features']:
                features.extend(result['features'])
            if 'roles' in result and result['roles']:
                roles.extend(result['roles'])

        # 创建完整的summary对象，确保所有字段都有默认值
        summary = {
            "total_features": len(set(features)),
            "total_roles": len(set(roles)),
            "features_list": list(set(features)),
            "roles_list": list(set(roles))
        }

        # 确保每个分析结果都有完整的字段
        processed_results = []
        for result in analysis_results:
            processed_result = {
                "sentence": result.get("sentence", ""),
                "type": result.get("type", "其他需求"),
                "features": result.get("features", []),
                "roles": result.get("roles", []),
                "business_objects": result.get("business_objects", []),
                "confidence": result.get("confidence", 0.0),
                "sentence_index": result.get("sentence_index", 0)
            }
            processed_results.append(processed_result)

        # 构建完整的响应数据 - 确保所有字段都存在
        response_data = {
            "success": True,
            "session_id": session_id,
            "filename": file.filename,
            "file_size": file_size,
            "sentence_count": len(sentences),
            "analysis_results": processed_results,  # 使用处理后的结果
            "summary": summary  # 确保summary字段存在
        }

        # 存储会话数据
        analysis_sessions[session_id] = {
            "upload_time": datetime.now().isoformat(),
            "filename": file.filename,
            "analysis_results": processed_results,
            "summary": summary
        }

        logger.info(
            f"分析完成，会话 {session_id}，识别出 {summary['total_features']} 个功能点和 {summary['total_roles']} 个角色")

        # 记录响应数据用于调试
        logger.debug(f"返回的响应数据: {json.dumps(response_data, ensure_ascii=False, indent=2)}")

        return response_data

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"文件处理失败: {str(e)}", exc_info=True)
        # 返回结构化的错误响应
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "detail": f"文件处理失败: {str(e)}"
            }
        )


@app.get("/api/analyze/{session_id}")
async def get_analysis(session_id: str):
    """获取分析结果"""
    if session_id not in analysis_sessions:
        raise HTTPException(status_code=404, detail="会话不存在或已过期")

    session_data = analysis_sessions[session_id]

    # 确保返回的数据结构完整
    response_data = {
        "success": True,
        "session_id": session_id,
        "filename": session_data.get("filename", ""),
        "upload_time": session_data.get("upload_time", ""),
        "analysis_results": session_data.get("analysis_results", []),
        "summary": session_data.get("summary", {
            "total_features": 0,
            "total_roles": 0,
            "features_list": [],
            "roles_list": []
        })
    }

    return response_data


@app.get("/api/export")
async def export_results(session_id: str = None, format: str = "excel"):
    """导出分析结果 - 修复版本"""
    if not session_id:
        raise HTTPException(status_code=400, detail="缺少 session_id 参数")

    if session_id not in analysis_sessions:
        raise HTTPException(status_code=404, detail="会话不存在或已过期")

    session_data = analysis_sessions[session_id]
    analysis_results = session_data.get("analysis_results", [])

    try:
        if format == "excel":
            return await _export_excel(session_data, session_id)
        elif format == "json":
            return await _export_json(session_data, session_id)
        else:
            raise HTTPException(status_code=400, detail="不支持的导出格式")

    except Exception as e:
        logger.error(f"导出失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"导出失败: {str(e)}")


async def _export_excel(session_data: Dict, session_id: str):
    """导出Excel文件"""
    analysis_results = session_data.get("analysis_results", [])

    # 准备数据
    data = []
    for i, result in enumerate(analysis_results):
        data.append({
            "序号": i + 1,
            "需求句子": result.get("sentence", ""),
            "需求类型": result.get("type", "未知"),
            "功能点": "、".join(result.get("features", [])) if result.get("features") else "无",
            "相关角色": "、".join(result.get("roles", [])) if result.get("roles") else "无",
            "业务对象": "、".join(result.get("business_objects", [])) if result.get("business_objects") else "无",
            "置信度": f"{result.get('confidence', 0):.2f}" if 'confidence' in result else "未知"
        })

    # 创建DataFrame
    df = pd.DataFrame(data)

    # 创建统计信息sheet
    summary = session_data.get("summary", {})
    stats_df = pd.DataFrame([{
        "统计项": "总需求数",
        "数值": len(analysis_results)
    }, {
        "统计项": "功能需求数",
        "数值": len([r for r in analysis_results if r.get("type") == "功能需求"])
    }, {
        "统计项": "非功能需求数",
        "数值": len([r for r in analysis_results if r.get("type") == "非功能需求"])
    }, {
        "统计项": "性能需求数",
        "数值": len([r for r in analysis_results if r.get("type") == "性能需求"])
    }, {
        "统计项": "其他需求数",
        "数值": len([r for r in analysis_results if r.get("type") == "其他需求"])
    }, {
        "统计项": "识别功能点数",
        "数值": summary.get("total_features", 0)
    }, {
        "统计项": "识别角色数",
        "数值": summary.get("total_roles", 0)
    }])

    # 保存到文件
    export_filename = f"需求分析报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    export_path = f"exports/{export_filename}"

    with pd.ExcelWriter(export_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='需求分析详情', index=False)
        stats_df.to_excel(writer, sheet_name='统计信息', index=False)

        # 自动调整列宽
        worksheet = writer.sheets['需求分析详情']
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            worksheet.column_dimensions[column_letter].width = adjusted_width

    return FileResponse(
        export_path,
        filename=export_filename,
        media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )


async def _export_json(session_data: Dict, session_id: str):
    """导出JSON文件"""
    export_data = {
        "export_time": datetime.now().isoformat(),
        "session_id": session_id,
        "original_filename": session_data.get("filename", ""),
        "upload_time": session_data.get("upload_time", ""),
        "analysis_results": session_data.get("analysis_results", []),
        "summary": session_data.get("summary", {
            "total_features": 0,
            "total_roles": 0,
            "features_list": [],
            "roles_list": []
        })
    }

    export_filename = f"需求分析报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    export_path = f"exports/{export_filename}"

    with open(export_path, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)

    return FileResponse(
        export_path,
        filename=export_filename,
        media_type='application/json'
    )


@app.get("/api/statistics")
async def get_system_statistics():
    """获取系统统计信息"""
    total_sessions = len(analysis_sessions)
    total_files = len([f for f in os.listdir("uploads") if os.path.isfile(os.path.join("uploads", f))])

    return {
        "total_sessions": total_sessions,
        "total_files_processed": total_files,
        "server_uptime": "未知",
        "active_sessions": total_sessions
    }


@app.get("/api/test")
async def test_endpoint():
    """测试数据端点 - 用于验证数据结构"""
    test_data = {
        "success": True,
        "session_id": "test-session-123",
        "filename": "test_document.txt",
        "file_size": 1024,
        "sentence_count": 3,
        "analysis_results": [
            {
                "sentence": "用户必须能够通过用户名和密码登录系统。",
                "type": "功能需求",
                "features": ["登录"],
                "roles": ["用户"],
                "business_objects": ["用户名", "密码", "系统"],
                "confidence": 0.8,
                "sentence_index": 0
            },
            {
                "sentence": "系统需要支持商品搜索功能。",
                "type": "功能需求",
                "features": ["搜索"],
                "roles": ["用户"],
                "business_objects": ["商品"],
                "confidence": 0.7,
                "sentence_index": 1
            },
            {
                "sentence": "系统响应时间应小于3秒。",
                "type": "性能需求",
                "features": ["响应"],
                "roles": ["系统"],
                "business_objects": [],
                "confidence": 0.9,
                "sentence_index": 2
            }
        ],
        "summary": {
            "total_features": 2,
            "total_roles": 2,
            "features_list": ["登录", "搜索", "响应"],
            "roles_list": ["用户", "系统"]
        }
    }

    logger.info("测试端点被调用，返回测试数据")
    return test_data


if __name__ == "__main__":
    import uvicorn

    print("🚀 启动智能需求分析系统 v2.0...")
    print("📊 访问地址: http://localhost:8000")
    print("🔧 API文档: http://localhost:8000/docs")
    print("❤️  健康检查: http://localhost:8000/api/health")
    print("🧪 测试端点: http://localhost:8000/api/test")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True
    )