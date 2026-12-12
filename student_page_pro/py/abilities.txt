"""Shared lexicon: the 10-ability taxonomy and a tool list.

The SAME patterns read JDs (to get ability weights) and resume entries (to get evidence),
so a brand-new JD can be scored without hand-labelling.

11 Dec 2026: word boundaries added to 6 patterns that matched inside other words
(persona~personalized, valuation~evaluation, invest~investigated, rest~interest/forest, rust~trust/robust,
thesis~synthesis/hypothesis). See model_data/FEATURES.md, "Lexicon fix".
"""
import re

ABILITIES = ['tech', 'data', 'product', 'leadership', 'comms', 'ownership',
             'research', 'problem_solving', 'business', 'design']

ABILITY_NAMES = {
    'tech': 'technical depth (ML/AI/engineering)', 'data': 'data / analytics',
    'product': 'product sense', 'leadership': 'leadership',
    'comms': 'communication / stakeholder', 'ownership': 'ownership',
    'research': 'research', 'problem_solving': 'problem-solving / CP',
    'business': 'business / finance', 'design': 'design',
}

_T = {
 'tech': [r'machine learning', r'\bml\b', r'deep learning', r'neural net', r'pytorch', r'tensorflow', r'keras',
          r'scikit|sklearn', r'xgboost|lightgbm|catboost', r'transformer', r'\bllms?\b|large language model',
          r'gen ?ai|generative ai', r'\brag\b|retrieval[- ]augmented', r'langchain|langgraph|llamaindex|crew\.?ai|autogen',
          r'agentic|ai agents?|\bagents?\b', r'\bnlp\b|natural language', r'computer vision|\bcv\b|opencv|image (classification|segmentation)|object detection|yolo',
          r'\bcnn|lstm|gru\b|\brnn\b|\bgan\b|diffusion', r'fine[- ]?tun', r'embedding', r'model (training|deployment)|train(ed|ing) (a |the )?model',
          r'deploy', r'inference|latency|throughput', r'quantiz|quantis|distillation|pruning|onnx|tensorrt|vllm|cuda|gpu',
          r'\bapi\b|apis\b|\brest\b|restful|fastapi|flask|django|node\.?js|spring boot', r'backend|microservice|full[- ]stack',
          r'docker|kubernetes|ci/cd|mlops', r'\bspark\b|pyspark|hadoop|hive\b|airflow|kafka|snowflake|databricks',
          r'\baws\b|azure|\bgcp\b|cloud', r'data pipeline|etl\b|pipelines?', r'speech|audio|text[- ]to[- ]speech|speech[- ]to[- ]text|\bstt\b|\btts\b',
          r'recommend(er|ation) system', r'reinforcement learning', r'c\+\+|java\b|golang|\brust\b|typescript',
          r'object[- ]oriented|software (engineering|design)', r'classification|clustering|random forest|regression model|gradient boost'],
 'data': [r'\bsql\b|mysql|postgres|bigquery|trino|presto', r'\bexcel\b|spreadsheet', r'dashboard', r'power ?bi|tableau|looker|metabase',
          r'analy([sz](e|ed|is|es|ing)|tics?|tical)', r'insights?', r'\bkpis?\b|metrics?', r'statistic', r'hypothesis', r'a/b test|ab test',
          r'forecast', r'\beda\b|exploratory', r'visuali[sz]', r'pandas|numpy', r'cohort|segmentation', r'report(ing|s)\b',
          r'data[- ]driven', r'(large|big|huge) (data ?sets?|data)|datasets?', r'time series|arima', r'regression',
          r'probability|sampling|distribution', r'data (cleaning|collection|validation|mining)', r'google analytics|ga4|mixpanel|amplitude'],
 'product': [r'product (management|manager|analy|sense|metric|kpi|decision|strategy|feature|performance|roadmap|journey|launch)',
             r'funnel', r'retention|churn', r'a/b test|ab test|experimentation|experiments?\b', r'\bmvp\b', r'roadmap', r'\bprd\b',
             r'\bpersonas?\b', r'(user|customer|product) journey', r'engagement', r'conversion', r'prioriti[sz]',
             r'user (research|interview|feedback|behaviou?r|needs|insight)|survey', r'go[- ]to[- ]market|\bgtm\b',
             r'customer experience|user experience|\bux\b', r'feature (impact|adoption|success|usage)', r'growth (metric|loop|hack|team|analytic)|user growth',
             r'\bpm\b|product owner', r'event tracking|instrumentation|telemetry', r'competitor'],
 'leadership': [r'\bled\b|\blead(ing|s)?\b', r'team of|\d+\+? ?(member|people|volunteer)', r'managed|manage\b|management of',
                r'\bhead(ed)?\b', r'captain', r'coordinat', r'organi[sz](ed|ing)', r'mentor', r'spearhead', r'oversaw|supervised',
                r'president|secretary|convener|convenor', r'leader'],
 'comms': [r'stakeholder', r'client', r'present(ed|ation|ing)?\b', r'communicat', r'collaborat', r'cross[- ]functional',
           r'partner(ed|ing|ship)?', r'negotiat', r'sponsor', r'pitch', r'outreach', r'liaison|liais', r'public speaking|anchor',
           r'write[- ]ups?|documentation|technical writing|blog', r'explain', r'interpersonal', r'workshop|session|taught|teaching'],
 'ownership': [r'end[- ]to[- ]end', r'\bown(ed|ership)?\b', r'launch', r'found(ed|er)|co-?founder', r'from scratch',
               r'initiat', r'independent', r'self[- ]start', r'\bdr(o|i)ve\b|drove|driving', r'shipped|production',
               r'conceptuali[sz]', r'built and (deployed|launched)', r'impact', r'automat'],
 'research': [r'research', r'\bpapers?\b', r'publication|published', r'journal', r'conference|ieee|neurips|icml|cvpr|acl\b',
              r'\bnovel\b', r'propos(ed|e) (a|an|new)', r'\bthesis|\btheses\b', r'literature', r'state[- ]of[- ]the[- ]art|\bsota\b',
              r'academic', r'\bprof\b\.?|professor|under the guidance', r'reproduc', r'ablation', r'benchmark'],
 'problem_solving': [r'problem[- ]solv', r'codeforces|codechef|leetcode|atcoder|hackerrank', r'competitive programming',
                     r'\bicpc\b', r'kaggle', r'hackathon', r'olympiad', r'data structures', r'algorithms?\b', r'puzzle',
                     r'quantitative|quant\b|math(ematic)?', r'structured thinking|critical thinking|analytical (skills|thinking)',
                     r'jee|rank\b', r'optimi[sz]', r'specialist|expert|candidate master|\d star'],
 'business': [r'business', r'revenue', r'\bcost', r'margin', r'profit', r'financ', r'\bmarkets?\b|marketing', r'pricing',
              r'strateg', r'consult', r'\bvaluations?\b', r'\binvest(ment|ments|or|ors|ing|ed|s)?\b', r'trading|trades|derivatives|commodit|fixed income|equity|portfolio',
              r'\brisk\b', r'credit|loan|lending|collections', r'fintech|bank', r'sales', r'p&l|\broi\b', r'commerc|e-commerce',
              r'economic', r'operations|supply chain', r'market (research|sizing)'],
 'design': [r'design principles?|good vs\.? bad design', r'\bui\b|ui/ux|user interface', r'figma|adobe xd|sketch\b',
            r'wireframe', r'prototyp', r'graphic', r'visual design|branding', r'illustrator|photoshop|canva|blender',
            r'design (team|club|head|coordinator|secretary|lead)', r'poster'],
}
PATTERNS = {a: [re.compile(p, re.I) for p in ps] for a, ps in _T.items()}

TOOLS = {
 'python': r'python', 'sql': r'\bsql\b|mysql|postgres|bigquery|trino|presto', 'r_lang': r'\bR\b(?![&-])',
 'excel': r'\bexcel\b', 'powerbi_tableau': r'power ?bi|tableau|looker', 'pytorch': r'pytorch|torch\b',
 'tensorflow_keras': r'tensorflow|keras', 'sklearn': r'scikit|sklearn', 'xgboost': r'xgboost|lightgbm|catboost',
 'spark': r'spark|pyspark', 'hadoop_hive': r'hadoop|\bhive\b', 'aws': r'\baws\b|sagemaker|emr\b',
 'azure_gcp': r'azure|\bgcp\b|google cloud', 'docker_k8s': r'docker|kubernetes', 'llm': r'\bllms?\b|gpt|gemini|claude|llama|mistral',
 'rag': r'\brag\b|retrieval[- ]augmented', 'langchain': r'langchain|langgraph|crew\.?ai|autogen|llamaindex',
 'huggingface': r'hugging ?face|transformers', 'nlp': r'\bnlp\b|natural language', 'cv': r'computer vision|opencv|yolo',
 'fastapi_flask': r'fastapi|flask|django', 'react_js': r'react|next\.js|typescript|javascript|node\.?js',
 'java': r'\bjava\b', 'cpp': r'c\+\+', 'golang_rust': r'golang|\brust\b', 'snowflake': r'snowflake|redshift|databricks',
 'airflow_kafka': r'airflow|kafka', 'nosql_db': r'mongodb|redis|opensearch|elasticsearch', 'ga_analytics': r'google analytics|ga4|mixpanel|amplitude',
 'ab_testing': r'a/b test|ab test|experimentation', 'stats': r'statistic|hypothesis test|probability',
 'inference_opt': r'onnx|tensorrt|vllm|quantiz|quantis|cuda', 'speech': r'speech|audio|\btts\b|\bstt\b',
 'git': r'\bgit\b|github', 'timeseries': r'time series|arima', 'deep_learning': r'deep learning|neural net|\bcnn|lstm',
 'genai': r'gen ?ai|generative ai', 'agents': r'agentic|ai agents?', 'recsys': r'recommend(er|ation) system',
}
TOOL_PAT = {k: re.compile(v, re.I if k != 'r_lang' else 0) for k, v in TOOLS.items()}


def ability_hits(text):
    """Number of distinct lexicon terms of each ability found in text."""
    return {a: sum(1 for p in PATTERNS[a] if p.search(text)) for a in ABILITIES}


def tools_in(text):
    return {k for k, p in TOOL_PAT.items() if p.search(text)}
