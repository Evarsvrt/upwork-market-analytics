"""Parser module for extracting structured Upwork job data from .docx exports."""

from __future__ import annotations

import io
import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import BinaryIO, Union

import docx
import pandas as pd

logger = logging.getLogger(__name__)

CSV_COLUMNS: list[str] = [
    "title",
    "posted_when",
    "freshness",
    "budget_type",
    "rate_min",
    "rate_max",
    "experience_level",
    "duration",
    "workload",
    "client_country",
    "client_hire_rate",
    "member_since",
    "client_tenure",
    "proposals_count",
    "interviewing_count",
    "last_viewed",
    "skills",
    "domain",
    "summary",
]

DOMAIN_CATEGORIES: list[str] = [
    "Full-Stack / Web",
    "AI / ML",
    "Backend / API",
    "Data Engineering",
    "Mobile",
    "FinTech",
    "E-commerce",
    "Other",
]

COUNTRY_MAP: dict[str, str] = {
    "USA": "United States",
    "US": "United States",
    "U.S.": "United States",
    "UNITED STATES": "United States",
    "UK": "United Kingdom",
    "U.K.": "United Kingdom",
    "GBR": "United Kingdom",
    "UNITED KINGDOM": "United Kingdom",
    "BRA": "Brazil",
    "BRAZIL": "Brazil",
    "POL": "Poland",
    "POLAND": "Poland",
    "CAN": "Canada",
    "CANADA": "Canada",
    "AUS": "Australia",
    "AUSTRALIA": "Australia",
    "DEU": "Germany",
    "GER": "Germany",
    "GERMANY": "Germany",
    "IND": "India",
    "INDIA": "India",
    "NZL": "New Zealand",
    "NEW ZEALAND": "New Zealand",
    "NLD": "Netherlands",
    "NETHERLANDS": "Netherlands",
    "FRA": "France",
    "FRANCE": "France",
    "ESP": "Spain",
    "SPAIN": "Spain",
    "ITA": "Italy",
    "ITALY": "Italy",
    "UKR": "Ukraine",
    "UKRAINE": "Ukraine",
    "ISR": "Israel",
    "ISRAEL": "Israel",
    "ARE": "United Arab Emirates",
    "UAE": "United Arab Emirates",
    "UNITED ARAB EMIRATES": "United Arab Emirates",
    "SGP": "Singapore",
    "SINGAPORE": "Singapore",
    "CHE": "Switzerland",
    "SWITZERLAND": "Switzerland",
    "SWE": "Sweden",
    "SWEDEN": "Sweden",
    "IRL": "Ireland",
    "IRELAND": "Ireland",
    "NOR": "Norway",
    "NORWAY": "Norway",
    "DNK": "Denmark",
    "DENMARK": "Denmark",
    "FIN": "Finland",
    "FINLAND": "Finland",
    "AUT": "Austria",
    "AUSTRIA": "Austria",
    "BEL": "Belgium",
    "BELGIUM": "Belgium",
    "PRT": "Portugal",
    "PORTUGAL": "Portugal",
    "MEX": "Mexico",
    "MEXICO": "Mexico",
    "ARG": "Argentina",
    "ARGENTINA": "Argentina",
    "JPN": "Japan",
    "JAPAN": "Japan",
    "KOR": "South Korea",
    "SOUTH KOREA": "South Korea",
    "ZAF": "South Africa",
    "SOUTH AFRICA": "South Africa",
}

SKILL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("React", re.compile(r"(?i)\bReact(?:\.js)?\b(?!\s+Native\b)")),
    ("Next.js", re.compile(r"(?i)\bNext\.?js\b")),
    ("TypeScript", re.compile(r"(?i)\bTypeScript\b")),
    ("JavaScript", re.compile(r"(?i)\bJavaScript\b")),
    ("Tailwind CSS", re.compile(r"(?i)\bTailwind(?:\s+CSS)?\b")),
    ("shadcn/ui", re.compile(r"(?i)(?<!\w)shadcn(?:/ui)?(?!\w)")),
    ("Blazor", re.compile(r"(?i)\bBlazor\b")),
    ("Vite", re.compile(r"(?i)\bVite\b")),
    ("Vue.js", re.compile(r"(?i)\bVue\.?js\b")),
    ("Angular", re.compile(r"(?i)\bAngular\b")),
    ("PWA", re.compile(r"(?i)\b(?:PWA|Progressive\s+Web\s+App)\b")),
    ("Figma", re.compile(r"(?i)\bFigma\b")),
    ("Python", re.compile(r"(?i)\bPython\b")),
    ("Node.js", re.compile(r"(?i)\bNode\.?js\b")),
    ("C#", re.compile(r"(?i)(?<!\w)C#(?!\w)")),
    (".NET", re.compile(r"(?i)(?<!\w)(?:ASP\.NET(?:\s+Core)?|\.NET(?:\s*\d+\+?)?)(?!\w)")),
    ("EF Core", re.compile(r"(?i)\b(?:EF\s+Core|Entity\s+Framework)\b")),
    ("FastAPI", re.compile(r"(?i)\bFastAPI\b")),
    ("Django", re.compile(r"(?i)\bDjango\b")),
    ("Flask", re.compile(r"(?i)\bFlask\b")),
    ("Java", re.compile(r"(?i)\bJava\b(?!\s*Script)")),
    ("Ruby on Rails", re.compile(r"(?i)\bRuby\s+on\s+Rails\b")),
    (
        "Go",
        re.compile(
            r"(?i)\bGolang\b|"
            r"(?-i:\bGo\b)(?=\s*[,/)&+]|\s+(?:and|or|developer|engineer|backend|microservices|services|APIs?)\b|$)"
        ),
    ),
    ("PHP", re.compile(r"(?i)\bPHP\b")),
    ("Laravel", re.compile(r"(?i)\bLaravel\b")),
    ("Rust", re.compile(r"(?i)\bRust\b")),
    ("REST / APIs", re.compile(r"(?i)\b(?:REST(?:ful)?\s+APIs?|Webhooks?|API\s+Integrations?|designing\s+APIs|documented\s+API|external\s+APIs?)\b")),
    ("GraphQL", re.compile(r"(?i)\bGraphQL\b")),
    ("PowerShell", re.compile(r"(?i)\bPowerShell\b")),
    ("Bicep", re.compile(r"(?i)\bBicep\b")),
    ("Excel / VBA", re.compile(r"(?i)\b(?:Excel\s*/\s*VBA|Excel\s+VBA|VBA)\b")),
    ("Flutter", re.compile(r"(?i)\bFlutter\b")),
    ("React Native", re.compile(r"(?i)\bReact\s+Native\b")),
    ("iOS", re.compile(r"(?<!\w)(?:iOS|iPhone)\b")),
    ("Android", re.compile(r"(?i)\bAndroid\b")),
    ("Swift", re.compile(r"(?i)\bSwift\b")),
    ("Kotlin", re.compile(r"(?i)\bKotlin\b")),
    ("PostgreSQL", re.compile(r"(?i)\b(?:PostgreSQL|Postgres)\b")),
    ("SQL Server / Azure SQL", re.compile(r"(?i)\b(?:Azure\s+SQL|SQL\s+Server|MS\s+SQL|T-SQL)\b")),
    ("Supabase", re.compile(r"(?i)\bSupabase\b")),
    ("Firebase", re.compile(r"(?i)\bFirebase\b")),
    ("Redis", re.compile(r"(?i)\bRedis\b")),
    ("Cosmos DB", re.compile(r"(?i)\bCosmos\s*DB\b")),
    ("MongoDB", re.compile(r"(?i)\bMongoDB\b")),
    ("MySQL", re.compile(r"(?i)\bMySQL\b")),
    ("Vector DB", re.compile(r"(?i)\b(?:Vector\s+(?:DB|Database|Store)s?|Pinecone|Weaviate|ChromaDB|Qdrant|pgvector)\b")),
    ("LLM / GenAI", re.compile(r"(?i)\b(?:LLMs?|Large\s+Language\s+Models?|Generative\s+AI|GenAI)\b")),
    ("OpenAI", re.compile(r"(?i)\bOpenAI\b")),
    ("Claude / Anthropic", re.compile(r"(?i)\b(?:Claude(?:\s+API|\s+Code)?|Anthropic)\b")),
    ("Gemini", re.compile(r"(?i)\bGemini\b")),
    ("RAG", re.compile(r"(?i)\b(?:RAG|Retrieval[- ]Augmented\s+Generation)\b")),
    ("AI Agents", re.compile(r"(?i)\b(?:AI\s+Agents?|Agentic\s+AI|Autonomous\s+Agents?|Multi-Agent)\b")),
    ("LangChain / LangGraph", re.compile(r"(?i)\b(?:LangChain|LangGraph)\b")),
    ("CrewAI / AutoGen", re.compile(r"(?i)\b(?:CrewAI|AutoGen|Semantic\s+Kernel|PydanticAI)\b")),
    ("Voice AI", re.compile(r"(?i)\b(?:Voice\s+AI|AI\s+voice\s+assistant|Voice-Controlled|Voice\s+assistants?|Speech-to-text|Text-to-speech)\b")),
    ("Prompt Engineering", re.compile(r"(?i)\bPrompt\s+Engineering\b")),
    ("Machine Learning", re.compile(r"(?i)\bMachine\s+Learning\b")),
    ("AI Workflow Automation", re.compile(r"(?i)\b(?:AI\s+workflow|workflow\s+automation|AI\s+automation|n8n|Make\.com|Zapier)\b")),
    ("AWS", re.compile(r"(?i)\b(?:AWS|Amazon\s+Web\s+Services|ECS)\b")),
    ("Azure", re.compile(r"(?i)\b(?:Microsoft\s+Azure|Azure(?:\s+Functions|\s+Service\s+Bus|\s+DevOps|\s+Blob\s+Storage)?)\b")),
    ("GCP", re.compile(r"(?i)\b(?:GCP|Google\s+Cloud)\b")),
    ("Docker", re.compile(r"(?i)\bDocker\b")),
    ("Kubernetes", re.compile(r"(?i)\bKubernetes\b")),
    ("Terraform", re.compile(r"(?i)\bTerraform\b")),
    ("CI/CD", re.compile(r"(?i)(?<!\w)(?:CI\s*/\s*CD|GitHub\s+Actions|Azure\s+DevOps|GitLab\s+CI)(?!\w)")),
    ("Vercel", re.compile(r"(?i)\bVercel\b")),
    ("Git", re.compile(r"(?i)\b(?:Git|GitHub|GitLab)\b")),
    ("ETL / Data Pipelines", re.compile(r"(?i)\b(?:ETL|ELT|Data\s+Pipelines?|Data\s+Integration|Data\s+Flows?)\b")),
    ("Apache Spark", re.compile(r"(?i)\b(?:Apache\s+Spark|PySpark|Spark)\b")),
    ("Data De-identification", re.compile(r"(?i)\b(?:de-identification|anonymisation|anonymization)\b")),
    ("Data Analytics / BI", re.compile(r"(?i)\b(?:Power\s+BI|Tableau|Looker|Business\s+Intelligence|Data\s+Analytics|Amazon\s+FBA\s+business\s+analysis)\b")),
    ("Stripe", re.compile(r"(?i)\bStripe\b")),
    ("Twilio", re.compile(r"(?i)\bTwilio\b")),
    ("Telegram API", re.compile(r"(?i)\bTelegram(?:\s+(?:Bot\s+API|Mini\s+Apps?|Ads\s+API|APIs?))?\b")),
    ("ERP / CRM", re.compile(r"(?i)\b(?:ERP|CRM)\b")),
    ("Amazon SP-API / FBA", re.compile(r"(?i)\b(?:SP-API|Seller\s+Central|Amazon\s+Advertising\s+API|Amazon\s+FBA)\b")),
    ("Google Drive API", re.compile(r"(?i)\bGoogle\s+Drive\b")),
    ("FHIR / Digital Health", re.compile(r"(?i)\b(?:FHIR|Digital\s+Health)\b")),
    ("OAuth2 / Entra ID", re.compile(r"(?i)\b(?:OAuth\s*2(?:\.0)?|Entra\s+ID|Key\s+Vault|Managed\s+Identit(?:y|ies))\b")),
    ("Cloud / Infrastructure", re.compile(r"(?i)\b(?:Cloud\s+(?:platforms?|infrastructure|services|application|architecture)|Infrastructure\s+as\s+Code|applications,\s+cloud,\s+data\s+and\s+infrastructure)\b")),
    ("System Architecture", re.compile(r"(?i)\b(?:System\s+Architecture|Application\s+Architecture|Technical\s+Architecture|Architectural\s+recommendations?|design\s+the\s+architecture|scalable\s+system\s+architecture)\b")),
    ("SaaS", re.compile(r"(?i)\bSaaS\b")),
]

DOMAIN_RULES: dict[str, dict[str, list[re.Pattern[str]]]] = {
    "Mobile": {
        "title": [
            re.compile(r"(?i)\bMobile\s+App(?:lication)?\b"),
            re.compile(r"(?i)\bReact\s+Native\b"),
            re.compile(r"(?i)\bFlutter\b"),
            re.compile(r"(?<!\w)(?:iOS|Android)\b"),
        ],
        "summary": [
            re.compile(r"(?i)\bFlutter\b"),
            re.compile(r"(?i)\bReact\s+Native\b"),
            re.compile(r"(?<!\w)iOS\b"),
            re.compile(r"(?i)\bAndroid\b"),
            re.compile(r"(?i)\bApp\s+Store\b"),
            re.compile(r"(?i)\bGoogle\s+Play\b"),
            re.compile(r"(?i)\bmobile\s+(?:app(?:lication)?|employee\s+application)\b"),
        ],
    },
    "Data Engineering": {
        "title": [
            re.compile(r"(?i)\bData\s+Engineer(?:ing)?\b"),
            re.compile(r"(?i)\bData\s+Integration\b"),
            re.compile(r"(?i)\bETL\b"),
            re.compile(r"(?i)\bData\s+Pipeline\b"),
        ],
        "summary": [
            re.compile(r"(?i)\bETL\b"),
            re.compile(r"(?i)\bSpark\b"),
            re.compile(r"(?i)\bdata\s+pipeline\b"),
            re.compile(r"(?i)\bde-identification\b"),
            re.compile(r"(?i)\banonymis(?:ation|zation)\b"),
            re.compile(r"(?i)\bcentralized\s+database\b"),
            re.compile(r"(?i)\blive\s+data\s+feeds?\b"),
            re.compile(r"(?i)\bbig\s+data\b"),
            re.compile(r"(?i)\bdata\s+flow\b"),
        ],
    },
    "E-commerce": {
        "title": [
            re.compile(r"(?i)\bAmazon\s+(?:Business\s+Analyst|FBA|Seller)\b"),
            re.compile(r"(?i)\b(?:Shopify|WooCommerce|Magento|E-?commerce)\b"),
        ],
        "summary": [
            re.compile(r"(?i)\bSeller\s+Central\b"),
            re.compile(r"(?i)\bSP-API\b"),
            re.compile(r"(?i)\bAmazon\s+FBA\b"),
            re.compile(r"(?i)\bAmazon\s+Advertising\b"),
            re.compile(r"(?i)\bPPC\b"),
            re.compile(r"(?i)\b(?:ROAS|ACOS|TACOS)\b"),
            re.compile(r"(?i)\bShopify\b"),
            re.compile(r"(?i)\bweb\s+stores?\b"),
        ],
    },
    "FinTech": {
        "title": [
            re.compile(r"(?i)\b(?:FinTech|Banking|Neobank|Crypto(?:currency)?|Blockchain|Trading\s+Platform|InsurTech|Wealth\s+Management)\b"),
        ],
        "summary": [
            re.compile(r"(?i)\b(?:FinTech|Banking|KYC|AML|Brokerage|DeFi|Credit\s+Scoring|Payment\s+Processing\s+Platform)\b"),
        ],
    },
    "AI / ML": {
        "title": [
            re.compile(r"(?i)\bAI\s+(?:Engineer|Developer|Infrastructure|Architect|workflow|Assistant|Agent)\b"),
            re.compile(r"(?i)\bAI\s*\(LLM\)\b"),
            re.compile(r"(?i)\b(?:Generative\s+AI|LLM|Machine\s+Learning|RAG|AI\s+Agents)\b"),
            re.compile(r"(?i)\bVoice-Controlled\b"),
        ],
        "summary": [
            re.compile(r"(?i)\bOpenAI\b"),
            re.compile(r"(?i)\bAnthropic\b"),
            re.compile(r"(?i)\bClaude\b"),
            re.compile(r"(?i)\bGemini\b"),
            re.compile(r"(?i)\bRAG\b"),
            re.compile(r"(?i)\bVector\s+(?:store|database|DB)\b"),
            re.compile(r"(?i)\bAI\s+Agents?\b"),
            re.compile(r"(?i)\bAgentic\s+AI\b"),
            re.compile(r"(?i)\b(?:LangChain|LangGraph)\b"),
            re.compile(r"(?i)\bPrompt\s+Engineering\b"),
            re.compile(r"(?i)\bLLMs?\b"),
            re.compile(r"(?i)\bGenerative\s+AI\b"),
            re.compile(r"(?i)\bAI\s+voice\s+assistant\b"),
        ],
    },
    "Backend / API": {
        "title": [
            re.compile(r"(?i)\b(?:Backend|Back-End|API\s+Developer)\b"),
            re.compile(r"(?i)\.NET\s*/\s*Azure\s+Integration"),
            re.compile(r"(?i)\bAzure\s+Integration\s+Consultant\b"),
        ],
        "summary": [
            re.compile(r"(?i)\bAzure\s+Functions\b"),
            re.compile(r"(?i)\bService\s+Bus\b"),
            re.compile(r"(?i)\bEF\s+Core\b"),
            re.compile(r"(?i)\bASP\.NET\b"),
            re.compile(r"(?i)\bCosmos\s*DB\b"),
            re.compile(r"(?i)\bPowerShell\b"),
            re.compile(r"(?i)\bCI/CD\b"),
            re.compile(r"(?i)\bMicroservices\b"),
            re.compile(r"(?i)\bREST\s+APIs?\b"),
        ],
    },
    "Full-Stack / Web": {
        "title": [
            re.compile(r"(?i)\bFull[- ]?Stack\b(?!\s+Mobile\b)"),
            re.compile(r"(?i)\bNext\.?js\b"),
            re.compile(r"(?i)\bReact\b(?!\s+Native\b)"),
            re.compile(r"(?i)\bSupplier\s+Relationship\s+Management\s+Platform\b"),
            re.compile(r"(?i)\bSaaS\s+Project\b"),
        ],
        "summary": [
            re.compile(r"(?i)\bReact\b(?!\s+Native\b)"),
            re.compile(r"(?i)\bNext\.?js\b"),
            re.compile(r"(?i)\bTypeScript\b"),
            re.compile(r"(?i)\bNode\.?js\b"),
            re.compile(r"(?i)\bSupabase\b"),
            re.compile(r"(?i)\bTailwind\b"),
            re.compile(r"(?i)\bshadcn\b"),
            re.compile(r"(?i)\b(?:PostgreSQL|Postgres)\b"),
            re.compile(r"(?i)\bCRM\b"),
            re.compile(r"(?i)\bfull-stack\b"),
        ],
    },
}

_TIME_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}\s*(?:AM|PM)\b", re.IGNORECASE)
_CLIENT_NOISE_RE = re.compile(
    r"(?i)^(?:"
    r"About\s+the\s+client|Payment\s+method|Phone\s+number|Rating\s+is|"
    r"[\d.]+\s+of\s+\d+\s+reviews?|\d+\s+jobs?\s+posted|\d+\s*%\s*hire\s+rate|"
    r"\$[\d.,]+[KM]?\s+total\s+spent|\$[\d.,]+\s*/\s*hr|\d[\d,]*\s+hires?|"
    r"[\d,]+\s+hours?|Member\s+since|Individual\s+client|Tech\s*&\s*IT|"
    r"Retail\s*&\s*Consumer|HR\s*&\s*Business|Mid-sized\s+company|"
    r"Small\s+company|Large\s+company|Enterprise\s+client|"
    r"Hourly|Fixed-price|Fixed\s+price|Duration|Expert|Intermediate|Entry|"
    r"[\d.]+|\$[\d.,]+|-"
    r")\b"
)
_TERMS_LINE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"(?i)^\$[\d,]+(?:\.\d{1,2})?(?:\s*[-–—]\s*\$[\d,]+(?:\.\d{1,2})?)?"
        r"(?:\s*(?:Hourly|Fixed-price|Fixed\s+price))?$"
    ),
    re.compile(r"^[-–—]$"),
    re.compile(r"(?i)^(?:Hourly|Fixed-price|Fixed\s+price|Est\.?\s*budget)$"),
    re.compile(
        r"(?i)^(?:Less\s+than\s+1\s+month|1\s+to\s+3\s+months|3\s+to\s+6\s+months|"
        r"More\s+than\s+6\s+months)(?:\s*Duration)?$"
    ),
    re.compile(r"(?i)^Duration$"),
    re.compile(
        r"(?i)^(?:Less\s+than\s+30\s+hrs/week|More\s+than\s+30\s+hrs/week|"
        r"30\+\s*hrs/week|Not\s+Sure|Hours\s+needed\s+not\s+sure)(?:\s*Hourly)?$"
    ),
    re.compile(
        r"(?i)^(?:Entry(?:\s+level)?|Intermediate|Expert)"
        r"(?:\s*(?:I\s+am\s+(?:looking\s+for|willing\s+to\s+pay)|"
        r"Looking\s+for\s+someone\s+relatively\s+new).*)?$"
    ),
    re.compile(
        r"(?i)^(?:I\s+am\s+(?:looking\s+for|willing\s+to\s+pay)|"
        r"Looking\s+for\s+someone\s+relatively\s+new)"
    ),
    re.compile(r"(?i)^(?:Remote\s+Job|Ongoing\s+project|One-time\s+project|Contract-to-hire)$"),
]
_HEADER_NOISE_RE = re.compile(
    r"(?i)^(?:DATE:\s*.+|Posted\s+.+|Worldwide|United\s+States\s+only|Summary|"
    r"Specialized\s+profiles\s+can\s+help.+|Description:?)$"
)


def extract_text_from_docx(source: Union[str, Path, BinaryIO, io.BytesIO]) -> str:
    """Read all paragraphs (and any table cell text) from a .docx file or stream."""
    doc = docx.Document(source)
    parts: list[str] = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            row_text = "\n".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    return "\n".join(parts)


def split_job_blocks(raw_text: str) -> list[str]:
    """Split raw document text into individual job posting blocks by '==='."""
    if not raw_text:
        return []
    blocks = [b.strip() for b in re.split(r"(?m)^\s*={3,}\s*$", raw_text) if b.strip()]
    if len(blocks) <= 1 and "===" in raw_text:
        blocks = [b.strip() for b in raw_text.split("===") if b.strip()]
    return blocks


def _is_terms_metadata_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return any(pat.match(stripped) for pat in _TERMS_LINE_PATTERNS)


def _locate_sections(lines: list[str]) -> tuple[int, int, int]:
    """Return (terms_idx, client_idx, activity_idx) line indices for a job block."""
    n = len(lines)

    # 1. Activity section
    activity_idx = n
    for i, line in enumerate(lines):
        if re.match(r"(?i)^Activity\s+on\s+this\s+job$", line.strip()):
            activity_idx = i
            break
    if activity_idx == n:
        for i, line in enumerate(lines):
            if re.match(r"(?i)^Proposals:\s*", line.strip()):
                activity_idx = i
                break

    # 2. Client section
    client_idx = activity_idx
    for i in range(activity_idx):
        if re.match(r"(?i)^About\s+the\s+client$", lines[i].strip()):
            client_idx = i
            break

    if client_idx == activity_idx:
        # Fallback when 'About the client' header is omitted
        candidate_indices: list[int] = []
        for i in range(activity_idx):
            s = lines[i].strip()
            if not s:
                continue
            if re.match(
                r"(?i)^(?:Payment\s+method|Phone\s+number|Rating\s+is|"
                r"\d+\s+jobs?\s+posted|Member\s+since\s+)",
                s,
            ):
                candidate_indices.append(i)
                break
        for i in range(activity_idx):
            s = lines[i].strip()
            if _TIME_RE.search(s):
                # Check if previous non-empty line is a country label
                j = i - 1
                while j >= 0 and not lines[j].strip():
                    j -= 1
                if j >= 0 and not _CLIENT_NOISE_RE.match(lines[j].strip()):
                    candidate_indices.append(j)
                else:
                    candidate_indices.append(i)
                break
        if candidate_indices:
            client_idx = min(candidate_indices)

    # 3. Job terms metadata cluster right above client_idx
    terms_idx = client_idx
    i = client_idx - 1
    while i >= 0:
        s = lines[i].strip()
        if not s:
            # Peek upwards to see if another metadata line exists before prose
            j = i - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            if j >= 0 and _is_terms_metadata_line(lines[j]):
                i -= 1
                continue
            break
        if _is_terms_metadata_line(s):
            terms_idx = i
            i -= 1
        else:
            break

    return terms_idx, client_idx, activity_idx


def _is_unrealistic_fixed_budget(value: float) -> bool:
    """Filter out obvious placeholder numbers (e.g. 123456, 999999) on Fixed-price jobs."""
    if value <= 0 or value > 1_000_000:
        return True
    digits = str(int(round(value)))
    if len(digits) >= 4 and (
        digits in "1234567890"
        or digits in "9876543210"
        or len(set(digits)) == 1
    ):
        return True
    return False


def _extract_budget_and_rates(terms_text: str) -> tuple[str, float | None, float | None]:
    """Extract budget_type, rate_min, and rate_max from the job terms cluster."""
    budget_type = "Unknown"
    rate_min: float | None = None
    rate_max: float | None = None

    try:
        has_fixed = bool(re.search(r"(?i)\bfixed[\s-]*price\b|\best\.?\s*budget\b", terms_text))
        has_hourly = bool(re.search(r"(?i)\bhourly\b", terms_text))
        range_match = re.search(
            r"\$(\d[\d,]*(?:\.\d{1,2})?)\s*[-–—]\s*\$(\d[\d,]*(?:\.\d{1,2})?)",
            terms_text,
            flags=re.DOTALL,
        )

        if has_fixed:
            budget_type = "Fixed"
            fixed_match = re.search(
                r"(?i)\$(\d[\d,]*(?:\.\d{1,2})?)\s*(?:\n\s*)?(?:fixed[\s-]*price|est\.?\s*budget)"
                r"|(?:fixed[\s-]*price|est\.?\s*budget)\s*:?\s*(?:\n\s*)?\$(\d[\d,]*(?:\.\d{1,2})?)",
                terms_text,
            )
            if fixed_match:
                raw_val = fixed_match.group(1) or fixed_match.group(2)
                val = float(raw_val.replace(",", ""))
                if not _is_unrealistic_fixed_budget(val):
                    rate_min = val
                    rate_max = val
        elif has_hourly or range_match:
            budget_type = "Hourly"
            if range_match:
                rate_min = float(range_match.group(1).replace(",", ""))
                rate_max = float(range_match.group(2).replace(",", ""))
                if rate_min > rate_max:
                    rate_min, rate_max = rate_max, rate_min
            else:
                single_match = re.search(
                    r"(?i)\$(\d[\d,]*(?:\.\d{1,2})?)(?=\s*(?:\n\s*)?hourly\b|\s*/\s*hr)",
                    terms_text,
                ) or re.search(r"\$(\d[\d,]*(?:\.\d{1,2})?)", terms_text)
                if single_match:
                    val = float(single_match.group(1).replace(",", ""))
                    rate_min = val
                    rate_max = val
    except Exception as exc:
        logger.warning("Failed parsing budget/rates: %s", exc)

    return budget_type, rate_min, rate_max


def _extract_experience(terms_text: str) -> str:
    try:
        m = re.search(r"(?i)\b(Entry(?:\s+level)?|Intermediate|Expert)\b", terms_text)
        if not m:
            return "Not specified"
        val = m.group(1).lower()
        if val.startswith("entry"):
            return "Entry"
        if val == "intermediate":
            return "Intermediate"
        if val == "expert":
            return "Expert"
    except Exception as exc:
        logger.warning("Failed parsing experience level: %s", exc)
    return "Not specified"


def _extract_duration(terms_text: str) -> str:
    try:
        m = re.search(
            r"(?i)\b(Less than 1 month|1 to 3 months|3 to 6 months|More than 6 months)\b",
            terms_text,
        )
        if m:
            mapping = {
                "less than 1 month": "Less than 1 month",
                "1 to 3 months": "1 to 3 months",
                "3 to 6 months": "3 to 6 months",
                "more than 6 months": "More than 6 months",
            }
            return mapping.get(m.group(1).lower(), m.group(1))
    except Exception as exc:
        logger.warning("Failed parsing duration: %s", exc)
    return "Not specified"


def _extract_workload(terms_text: str) -> str:
    try:
        m = re.search(
            r"(?i)\b(Less than 30 hrs/week|More than 30 hrs/week|30\+\s*hrs/week|Not Sure|Hours needed not sure)\b",
            terms_text,
        )
        if m:
            val = m.group(1).lower()
            if "less than 30" in val:
                return "Less than 30 hrs/week"
            if "more than 30" in val or "30+" in val:
                return "30+ hrs/week"
            if "not sure" in val:
                return "Not sure"
    except Exception as exc:
        logger.warning("Failed parsing workload: %s", exc)
    return "Not specified"


def _normalize_country(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw.strip(" ,.-"))
    upper = cleaned.upper()
    if upper in COUNTRY_MAP:
        return COUNTRY_MAP[upper]
    return cleaned if cleaned else "Unknown"


def _extract_client_country(client_text: str) -> str:
    try:
        c_lines = [ln.strip() for ln in client_text.splitlines() if ln.strip()]
        for idx, line in enumerate(c_lines):
            if _TIME_RE.search(line):
                # Prefer the preceding line if it looks like a standalone country label
                if idx > 0 and not _CLIENT_NOISE_RE.match(c_lines[idx - 1]):
                    candidate = c_lines[idx - 1]
                    if re.match(r"^[A-Za-z][A-Za-z .'-]{1,40}$", candidate):
                        return _normalize_country(candidate)
                # Fallback if country and time are on the same line
                before_time = _TIME_RE.sub("", line).strip()
                if before_time and not _CLIENT_NOISE_RE.match(before_time):
                    if before_time.upper() in COUNTRY_MAP:
                        return COUNTRY_MAP[before_time.upper()]
                    return _normalize_country(before_time)

        # Fallback: direct match of known countries/codes
        for line in c_lines:
            if line.upper() in COUNTRY_MAP:
                return COUNTRY_MAP[line.upper()]
    except Exception as exc:
        logger.warning("Failed parsing client country: %s", exc)
    return "Unknown"


def _extract_hire_rate(client_text: str) -> float | None:
    try:
        m = re.search(r"(?i)(\d{1,3})\s*%\s*hire\s*rate", client_text)
        if m:
            return float(int(m.group(1)))
    except Exception as exc:
        logger.warning("Failed parsing client hire rate: %s", exc)
    return None


def _extract_member_since(client_text: str) -> tuple[str, str]:
    """Extract client registration date and tenure category."""
    member_since = "Unknown"
    client_tenure = "Невідомо"
    try:
        m = re.search(
            r"(?i)Member\s+since\s+([A-Za-z]+\s+\d{1,2},?\s*\d{4}|\d{4})",
            client_text,
        ) or re.search(r"(?i)Member\s+since\s+([^\n]+)", client_text)
        if m:
            member_since = re.sub(r"\s+", " ", m.group(1).strip())
            yr_match = re.search(r"(19\d{2}|20\d{2})", member_since)
            if yr_match:
                year = int(yr_match.group(1))
                client_tenure = (
                    "Новий (2026)" if year >= 2026 else "З досвідом (до 2026)"
                )
    except Exception as exc:
        logger.warning("Failed parsing member_since: %s", exc)
    return member_since, client_tenure


def _extract_activity(activity_text: str) -> tuple[str, int, str]:
    proposals = "Unknown"
    interviewing = 0
    last_viewed = "Not viewed"

    next_label_re = re.compile(
        r"(?i)^(?:Proposals|Last\s+viewed\s+by\s+client|Hires|Interviewing|Invites\s+sent|Unanswered\s+invites):?$"
    )

    try:
        m_prop = re.search(r"(?i)Proposals:\s*\n?\s*([^\n]+)", activity_text)
        if m_prop:
            val = m_prop.group(1).strip()
            if val and not next_label_re.match(val):
                proposals = val
    except Exception as exc:
        logger.warning("Failed parsing proposals_count: %s", exc)

    try:
        m_int = re.search(r"(?i)Interviewing:\s*\n?\s*(\d+)", activity_text)
        if m_int:
            interviewing = int(m_int.group(1))
    except Exception as exc:
        logger.warning("Failed parsing interviewing_count: %s", exc)

    try:
        m_view = re.search(r"(?i)Last\s+viewed\s+by\s+client:\s*\n?\s*([^\n]+)", activity_text)
        if m_view:
            val = m_view.group(1).strip()
            if val and not next_label_re.match(val):
                last_viewed = val
    except Exception as exc:
        logger.warning("Failed parsing last_viewed: %s", exc)

    return proposals, interviewing, last_viewed


def _classify_freshness(posted_when: str) -> str:
    """Classify posting recency string into one of four standardized buckets."""
    if not posted_when or posted_when == "Not specified":
        return "Не вказано"

    low = posted_when.lower()
    if any(
        tok in low
        for tok in ("just now", "second", "minute", "hour", "today", "yesterday", "1 day ago")
    ):
        return "Сьогодні / Вчора"

    m_days = re.search(r"\b(\d+)\s+days?\s+ago\b", low)
    if m_days:
        days = int(m_days.group(1))
        if days <= 1:
            return "Сьогодні / Вчора"
        if days <= 3:
            return "2–3 дні тому"
        return "4+ днів тому"

    if any(tok in low for tok in ("week", "month", "year")):
        return "4+ днів тому"

    date_candidate = re.sub(r"(?i)^DATE:\s*", "", posted_when).strip()
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%m/%d/%Y", "%b %d, %Y", "%B %d, %Y"):
        try:
            parsed_dt = datetime.strptime(date_candidate, fmt).date()
            delta_days = max(0, (date.today() - parsed_dt).days)
            if delta_days <= 1:
                return "Сьогодні / Вчора"
            if delta_days <= 3:
                return "2–3 дні тому"
            return "4+ днів тому"
        except ValueError:
            continue

    return "Не вказано"


def _extract_posted_when(lines: list[str], terms_idx: int) -> tuple[str, str]:
    """Extract raw posting timestamp/date line and normalized freshness bucket."""
    posted_when = "Not specified"
    try:
        header_lines = [ln.strip() for ln in lines[:terms_idx] if ln.strip()][:8]
        date_fallback: str | None = None
        for ln in header_lines:
            if re.match(r"(?i)^Posted\s+.+", ln):
                posted_when = ln
                break
            m_date = re.match(r"(?i)^DATE:\s*(.+)$", ln)
            if m_date and date_fallback is None:
                date_fallback = f"DATE: {m_date.group(1).strip()}"
        if posted_when == "Not specified" and date_fallback:
            posted_when = date_fallback
    except Exception as exc:
        logger.warning("Failed parsing posted_when: %s", exc)
    return posted_when, _classify_freshness(posted_when)


def _clean_summary(lines: list[str], title: str, terms_idx: int) -> str:
    try:
        # Find title line index
        start_idx = 0
        for i, line in enumerate(lines[:terms_idx]):
            if line.strip() == title.strip():
                start_idx = i + 1
                break
        if start_idx == 0:
            for i, line in enumerate(lines[:terms_idx]):
                if line.strip():
                    start_idx = i + 1
                    break

        # Skip leading Upwork header noise lines
        while start_idx < terms_idx:
            s = lines[start_idx].strip()
            if not s or _HEADER_NOISE_RE.match(s):
                start_idx += 1
                continue
            break

        body_lines = lines[start_idx:terms_idx]
        # Drop leading markdown title duplicate if present
        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        if body_lines:
            first_clean = re.sub(r"^#+\s*", "", body_lines[0].strip())
            if first_clean.lower() == title.strip().lower():
                body_lines.pop(0)

        cleaned_lines: list[str] = []
        for ln in body_lines:
            s = ln.strip()
            if s and _HEADER_NOISE_RE.match(s):
                continue
            cleaned_lines.append(ln.rstrip())

        text = "\n".join(cleaned_lines)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text
    except Exception as exc:
        logger.warning("Failed cleaning summary: %s", exc)
        return ""


def _extract_skills(title: str, summary: str) -> str:
    combined = f"{title}\n{summary}"
    found: list[str] = []
    try:
        for skill_name, pattern in SKILL_PATTERNS:
            if pattern.search(combined):
                found.append(skill_name)
    except Exception as exc:
        logger.warning("Failed extracting skills: %s", exc)
    return ", ".join(found)


def _classify_domain(title: str, summary: str) -> str:
    try:
        scores: dict[str, int] = {dom: 0 for dom in DOMAIN_RULES}
        for dom, rules in DOMAIN_RULES.items():
            for pat in rules.get("title", []):
                if pat.search(title):
                    scores[dom] += 5
            for pat in rules.get("summary", []):
                if pat.search(summary):
                    scores[dom] += 1

        best_dom = max(scores, key=lambda d: scores[d])
        if scores[best_dom] < 2:
            return "Other"
        return best_dom
    except Exception as exc:
        logger.warning("Failed classifying domain: %s", exc)
        return "Other"


def parse_job_block(block: str) -> dict[str, object]:
    """Parse a single job text block into a dictionary matching CSV_COLUMNS."""
    lines = [line.rstrip() for line in block.splitlines()]
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    title = "Untitled Job"
    if non_empty:
        if re.match(r"(?i)^DATE:\s*", non_empty[0]) and len(non_empty) > 1:
            title = non_empty[1]
        else:
            title = non_empty[0]

    terms_idx, client_idx, activity_idx = _locate_sections(lines)
    terms_text = "\n".join(lines[terms_idx:client_idx])
    client_text = "\n".join(lines[client_idx:activity_idx])
    activity_text = "\n".join(lines[activity_idx:])

    posted_when, freshness = _extract_posted_when(lines, terms_idx)
    budget_type, rate_min, rate_max = _extract_budget_and_rates(terms_text)
    experience_level = _extract_experience(terms_text)
    duration = _extract_duration(terms_text)
    workload = _extract_workload(terms_text)
    client_country = _extract_client_country(client_text)
    client_hire_rate = _extract_hire_rate(client_text)
    member_since, client_tenure = _extract_member_since(client_text)
    proposals_count, interviewing_count, last_viewed = _extract_activity(activity_text)
    summary = _clean_summary(lines, title, terms_idx)
    skills = _extract_skills(title, summary)
    domain = _classify_domain(title, summary)

    return {
        "title": title,
        "posted_when": posted_when,
        "freshness": freshness,
        "budget_type": budget_type,
        "rate_min": rate_min,
        "rate_max": rate_max,
        "experience_level": experience_level,
        "duration": duration,
        "workload": workload,
        "client_country": client_country,
        "client_hire_rate": client_hire_rate,
        "member_since": member_since,
        "client_tenure": client_tenure,
        "proposals_count": proposals_count,
        "interviewing_count": interviewing_count,
        "last_viewed": last_viewed,
        "skills": skills,
        "domain": domain,
        "summary": summary,
    }


def parse_docx(source: Union[str, Path, BinaryIO, io.BytesIO]) -> pd.DataFrame:
    """Parse an Upwork jobs .docx file or binary stream into a structured DataFrame."""
    raw_text = extract_text_from_docx(source)
    blocks = split_job_blocks(raw_text)
    records = [parse_job_block(block) for block in blocks]
    df = pd.DataFrame(records, columns=CSV_COLUMNS)

    for col in ("rate_min", "rate_max", "client_hire_rate"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["interviewing_count"] = (
        pd.to_numeric(df["interviewing_count"], errors="coerce").fillna(0).astype(int)
    )
    return df


def parse_docx_to_csv(
    docx_path: Union[str, Path] = "upwork_jobs.docx",
    csv_path: Union[str, Path] = "jobs_clean.csv",
) -> pd.DataFrame:
    """Parse docx_path and write structured output to csv_path."""
    df = parse_docx(docx_path)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    base_dir = Path(__file__).resolve().parent
    input_docx = base_dir / "upwork_jobs.docx"
    output_csv = base_dir / "jobs_clean.csv"
    dataframe = parse_docx_to_csv(input_docx, output_csv)
    print(f"Parsed {len(dataframe)} jobs -> {output_csv}")
    print("Domains:", dataframe["domain"].value_counts().to_dict())
    print("Budget types:", dataframe["budget_type"].value_counts().to_dict())
    print("Countries:", dataframe["client_country"].value_counts().to_dict())
