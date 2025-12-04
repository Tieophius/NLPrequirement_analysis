import re
import logging
from typing import List, Dict, Tuple, Any
from collections import Counter

logger = logging.getLogger(__name__)


class NERModel:
    def __init__(self):
        logger.info("🚀 初始化智能需求分析模型...")

        # 初始化关键词库
        self._initialize_keywords()

        # 初始化模式匹配
        self._initialize_patterns()

        logger.info("✅ 需求分析模型加载完成!")

    def _initialize_keywords(self):
        """初始化关键词库"""
        # 功能需求关键词（动词相关）
        self.functional_verbs = {
            '登录', '注册', '搜索', '支付', '购买', '添加', '删除', '修改',
            '查询', '管理', '设置', '查看', '导入', '导出', '上传', '下载',
            '保存', '提交', '审核', '配置', '处理', '生成', '计算', '显示',
            '发布', '编辑', '更新', '备份', '恢复', '打印', '统计', '分析',
            '验证', '授权', '认证', '加密', '解密', '排序', '过滤', '通知',
            '创建', '维护', '监控', '调整', '优化', '部署', '测试', '调试'
        }

        # 功能需求触发词
        self.functional_trigger_words = {
            '应', '必须', '需要', '要求', '能够', '可以', '实现',
            '支持', '提供', '具备', '允许', '确保', '包括', '满足',
            '实现', '完成', '执行', '操作', '进行', '开展'
        }

        # 非功能需求关键词
        self.non_functional_keywords = {
            '性能', '安全', '可靠', '快速', '稳定', '兼容',
            '响应时间', '并发', '效率', '可用性', '可扩展',
            '可维护', '易用', '用户体验', '界面', '吞吐量',
            '负载', '压力', '容错', '备份', '恢复', '保密',
            '隐私', '完整性', '准确性', '精度', '延迟', '带宽'
        }

        # 性能指标关键词
        self.performance_indicators = {
            '秒', '毫秒', '并发数', '吞吐量', '响应时间', '延迟',
            'CPU', '内存', '存储', '带宽', '用户数', '请求数'
        }

        # 角色关键词
        self.role_keywords = {
            '用户', '管理员', '客户', '会员', '游客', '系统', '操作员',
            '开发者', '经理', '员工', '学生', '老师', '消费者', '供应商',
            '访客', '会员', '普通用户', '高级用户', '超级管理员', '审计员',
            '维护人员', '测试人员', '项目经理', '产品经理'
        }

        # 业务对象关键词
        self.business_objects = {
            '订单', '商品', '产品', '服务', '账户', '密码', '权限',
            '角色', '菜单', '日志', '报表', '统计', '配置', '参数',
            '文件', '数据', '信息', '记录', '详情', '列表'
        }

    def _initialize_patterns(self):
        """初始化匹配模式"""
        # 需求模式
        self.requirement_patterns = [
            r'(系统|软件|应用|程序)[应应该该]?(支持|提供|具备|允许|能够).*?功能',
            r'.*?必须.*?实现',
            r'.*?需要.*?支持',
            r'.*?可以.*?操作',
            r'.*?能够.*?完成',
        ]

        # 性能要求模式
        self.performance_patterns = [
            r'响应时间.*?[小于少低]于.*?\d+',
            r'并发.*?\d+',
            r'支持.*?\d+.*?用户',
            r'吞吐量.*?\d+',
        ]

    def classify_requirements(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """对需求句子进行分类和实体识别"""
        logger.info(f"开始分析 {len(sentences)} 个句子...")

        results = []
        for i, sentence in enumerate(sentences):
            try:
                analysis_result = self._analyze_sentence(sentence, i)
                if analysis_result:
                    results.append(analysis_result)
            except Exception as e:
                logger.warning(f"句子分析失败: {sentence[:50]}... - {str(e)}")
                continue

        logger.info(f"分析完成，共识别出 {len(results)} 个有效需求")
        return results

    def _analyze_sentence(self, sentence: str, index: int) -> Dict[str, Any]:
        """分析单个句子"""
        # 跳过明显非需求的句子
        if not self._is_potential_requirement(sentence):
            return None

        # 分类需求类型
        requirement_type = self._classify_requirement_type(sentence)

        # 提取实体
        features, roles, business_objs = self._extract_entities(sentence)

        # 计算置信度
        confidence = self._calculate_confidence(sentence, features, roles, requirement_type)

        # 只有置信度较高的结果才返回
        if confidence < 0.3 and requirement_type == "其他需求":
            return None

        return {
            'sentence': sentence,
            'type': requirement_type,
            'features': features,
            'roles': roles,
            'business_objects': business_objs,
            'confidence': confidence,
            'sentence_index': index
        }

    def _is_potential_requirement(self, sentence: str) -> bool:
        """判断是否为潜在需求句子 - 放宽条件"""
        # 放宽长度限制
        if len(sentence) < 5 or len(sentence) > 500:  # 从10-200放宽到5-500
            return False

        # 放宽需求词汇检查，包含任何动词或名词都认为是潜在需求
        all_keywords = self.functional_trigger_words | self.non_functional_keywords | self.functional_verbs | self.role_keywords

        # 检查是否包含任何关键词
        if not any(keyword in sentence for keyword in all_keywords):
            # 如果没有关键词，检查是否包含典型的需求句式
            requirement_phrases = [
                '应该', '必须', '需要', '要求', '能够', '可以',
                '实现', '支持', '提供', '具备', '允许'
            ]
            if not any(phrase in sentence for phrase in requirement_phrases):
                return False

        return True

    def _classify_requirement_type(self, sentence: str) -> str:
        """分类需求类型 - 改进版本"""
        sentence_lower = sentence

        # 检查功能需求
        functional_score = sum(1 for word in self.functional_trigger_words if word in sentence)
        functional_verb_score = sum(1 for word in self.functional_verbs if word in sentence)

        # 检查非功能需求
        non_functional_score = sum(1 for word in self.non_functional_keywords if word in sentence)

        # 检查性能需求
        performance_score = sum(1 for word in self.performance_indicators if word in sentence)

        # 基于分数分类（调整权重）
        total_functional = functional_score + functional_verb_score * 0.5

        if non_functional_score > 0 or performance_score > 0:
            if performance_score > 0:
                return "性能需求"
            return "非功能需求"
        elif total_functional > 0:
            return "功能需求"
        else:
            # 如果都不匹配，但句子看起来像需求，默认分类为功能需求
            if any(word in sentence for word in ['应', '必须', '需要', '要求']):
                return "功能需求"
            return "其他需求"

    def _extract_entities(self, sentence: str) -> Tuple[List[str], List[str], List[str]]:
        """提取实体：功能点、角色、业务对象"""
        features = []
        roles = []
        business_objs = []

        # 提取功能点（基于动词）
        words = re.findall(r'[\w\u4e00-\u9fff]+', sentence)
        for word in words:
            if word in self.functional_verbs:
                features.append(word)

        # 提取角色
        for role in self.role_keywords:
            if role in sentence:
                roles.append(role)

        # 提取业务对象
        for obj in self.business_objects:
            if obj in sentence:
                business_objs.append(obj)

        # 使用模式匹配提取更多功能点
        additional_features = self._extract_features_by_pattern(sentence)
        features.extend(additional_features)

        # 去重
        features = list(set(features))
        roles = list(set(roles))
        business_objs = list(set(business_objs))

        return features, roles, business_objs

    def _extract_features_by_pattern(self, sentence: str) -> List[str]:
        """使用模式匹配提取功能点"""
        features = []

        # 匹配"动词+名词"模式
        verb_noun_patterns = [
            r'(\w+)\s*管理',
            r'(\w+)\s*查询',
            r'(\w+)\s*设置',
            r'(\w+)\s*配置',
        ]

        for pattern in verb_noun_patterns:
            matches = re.findall(pattern, sentence)
            features.extend(matches)

        return features

    def _calculate_confidence(self, sentence: str, features: List[str],
                              roles: List[str], req_type: str) -> float:
        """计算分析置信度"""
        confidence = 0.0

        # 基础分数
        if req_type != "其他需求":
            confidence += 0.3

        # 实体分数
        if features:
            confidence += min(len(features) * 0.2, 0.4)

        if roles:
            confidence += min(len(roles) * 0.15, 0.3)

        # 模式匹配分数
        for pattern in self.requirement_patterns:
            if re.search(pattern, sentence):
                confidence += 0.1
                break

        # 限制在0-1之间
        return min(confidence, 1.0)

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "version": "2.0",
            "keyword_counts": {
                "functional_verbs": len(self.functional_verbs),
                "functional_triggers": len(self.functional_trigger_words),
                "non_functional_keywords": len(self.non_functional_keywords),
                "role_keywords": len(self.role_keywords),
                "business_objects": len(self.business_objects)
            },
            "patterns_count": len(self.requirement_patterns) + len(self.performance_patterns)
        }