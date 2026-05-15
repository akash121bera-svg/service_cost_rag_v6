import streamlit as st
import pandas as pd
import re
import os
import requests
from typing import Optional
from dotenv import load_dotenv
from engine.category_selector import get_shipment_category
from engine.uploaded_costs import (
    SERVICE_RATE_NAMES,
    build_comparison_factor_rows,
    build_costing_engine_chunks,
    calculate_uploaded_costs,
    find_vendor_matches,
    get_answer_quantity,
    get_rate_value,
    get_vendor_name,
)
from rag.pipeline import (
    build_gemini_rag_answer,
    dataframe_to_chunks,
    pdf_to_chunks,
    retrieve_uploaded_context,
)
from config.constants import (
    TAVILY_SEARCH_URL,
    TAVILY_SEARCH_LIMIT_PER_SESSION,
    SERVICE_COST_TERMS,
    WEB_SEARCH_TERMS,
    SERVICE_EXPLAIN_TERMS,
    SERVICE_CATEGORY_TERMS,
    VENDOR_DISCOVERY_TERMS,
    STRUCTURED_ANSWER_TERMS,
    VENDOR_SUPPLIER_TERMS,
    SPECIFIC_RATE_TERMS,
    AVAILABLE_VENDOR_TERMS,
    REASON_TERMS,
    COMPARISON_FACTOR_TERMS,
    COMPARE_OPTION_TERMS,
    BEST_CHEAPEST_TERMS,
    BEST_FOR_QUANTITY_TERMS,
    QUANTITY_CHANGE_TERMS,
)

load_dotenv()


# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

def is_service_cost_question(question: str) -> bool:
    """Check if question is within service-costing domain."""
    question_lower = question.lower()
    return any(term in question_lower for term in SERVICE_COST_TERMS)


def is_vendor_discovery_question(question: str) -> bool:
    """Check if question requires vendor/supplier discovery."""
    question_lower = question.lower()
    return any(term in question_lower for term in VENDOR_DISCOVERY_TERMS)


def has_vendor_or_supplier_term(question: str) -> bool:
    """Check if question contains vendor/supplier terminology."""
    question_lower = question.lower()
    return any(term in question_lower for term in VENDOR_SUPPLIER_TERMS)


def has_service_category(question: str) -> bool:
    """Check if question mentions a service category."""
    question_lower = question.lower()
    return any(term in question_lower for term in SERVICE_CATEGORY_TERMS)


def has_location_hint(question: str) -> bool:
    """Check if question contains location information."""
    question_lower = question.lower()

    if "near me" in question_lower:
        return False

    has_pin_code = bool(re.search(r"\b\d{5,6}\b", question_lower))
    has_near_location = bool(
        re.search(
            r"\b(?:near|nearby|near to|in|around)\s+(?:[a-z][a-z\s-]{2,}|\d{5,6})",
            question_lower,
        )
    )

    return has_pin_code or has_near_location


def is_location_vendor_search(question: str) -> bool:
    """Check if question is a location-based vendor search."""
    return has_vendor_or_supplier_term(question) and has_location_hint(question)


def validate_web_search_question(question: str) -> Optional[str]:
    """Validate question has required elements for web search."""
    if not is_vendor_discovery_question(question):
        return None

    missing_items = []

    if not has_service_category(question) and not has_vendor_or_supplier_term(question):
        missing_items.append("service category, such as packaging, sterilization, logistics, quality, or warehousing")

    if not has_location_hint(question):
        missing_items.append("location, such as city, area, or PIN code")

    if missing_items:
        return "Please include " + " and ".join(missing_items) + " before I search the web."

    return None


# =============================================================================
# DECISION FUNCTIONS
# =============================================================================

def should_use_web_search(question: str) -> bool:
    """Determine if web search is needed for this question."""
    if not is_service_cost_question(question):
        return False

    question_lower = question.lower()

    needs_search = any(term in question_lower for term in WEB_SEARCH_TERMS)
    needs_explanation = any(term in question_lower for term in SERVICE_EXPLAIN_TERMS)
    needs_location_vendor_search = is_location_vendor_search(question)
    asks_specific_uploaded_rate = any(
        term in question_lower
        for term in SPECIFIC_RATE_TERMS
    )

    return needs_location_vendor_search or needs_search or (needs_explanation and not asks_specific_uploaded_rate)


def should_use_structured_answer(question: str) -> bool:
    """Determine if structured CSV answer should be used."""
    question_lower = question.lower()
    structured_terms = (
        STRUCTURED_ANSWER_TERMS
        + AVAILABLE_VENDOR_TERMS
        + SPECIFIC_RATE_TERMS
        + COMPARISON_FACTOR_TERMS
        + BEST_CHEAPEST_TERMS
        + BEST_FOR_QUANTITY_TERMS
        + QUANTITY_CHANGE_TERMS
        + REASON_TERMS
    )
    return any(term in question_lower for term in structured_terms)


# =============================================================================
# SEARCH FUNCTIONS
# =============================================================================

def search_tavily(question: str, max_results: int = 5) -> list[dict]:
    """Search Tavily API for relevant results."""
    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise ValueError("Missing TAVILY_API_KEY in .env.")

    tavily_search_count = st.session_state.get("tavily_search_count", 0)

    if tavily_search_count >= TAVILY_SEARCH_LIMIT_PER_SESSION:
        raise ValueError(
            f"Tavily search limit reached for this session ({TAVILY_SEARCH_LIMIT_PER_SESSION})."
        )

    response = requests.post(
        TAVILY_SEARCH_URL,
        json={
            "api_key": api_key,
            "query": question,
            "search_depth": "basic",
            "max_results": max_results,
        },
        timeout=20,
    )
    response.raise_for_status()
    st.session_state["tavily_search_count"] = tavily_search_count + 1

    data = response.json()
    return data.get("results", [])


# =============================================================================
# EXTRACTION FUNCTIONS
# =============================================================================

def extract_phone_numbers(text: str) -> str:
    """Extract phone numbers from text."""
    phone_pattern = r"(?:\+?\d[\d\s().-]{7,}\d)"
    matches = re.findall(phone_pattern, text)

    cleaned_matches = []

    for match in matches:
        cleaned = re.sub(r"\s+", " ", match).strip(" .,-")
        digits = re.sub(r"\D", "", cleaned)

        if 8 <= len(digits) <= 15 and cleaned not in cleaned_matches:
            cleaned_matches.append(cleaned)

    return ", ".join(cleaned_matches)


def get_source_reliability(result: dict) -> str:
    """Determine reliability of search result source."""
    url = result.get("url", "").lower()
    score = result.get("score")

    if any(domain in url for domain in [".gov", ".edu", "iso.org", "fda.gov", "who.int"]):
        return "High: official or standards source"

    if score is not None and score >= 0.75:
        return "Medium-high: strong search match"

    if any(domain in url for domain in ["indiamart", "justdial", "tradeindia", "exportersindia"]):
        return "Medium: directory listing, verify directly"

    return "Medium: verify directly with vendor"


def extract_location_hint(question: str) -> str:
    """Extract location hint from question."""
    pin_code_match = re.search(r"\b\d{5,6}\b", question)

    if pin_code_match:
        return pin_code_match.group()

    location_match = re.search(
        r"\b(?:near|nearby|near to|in|around|to)\s+([a-z][a-z\s-]{2,})",
        question.lower(),
    )

    if location_match:
        return location_match.group(1).strip()

    return ""


# =============================================================================
# QUERY BUILDING FUNCTIONS
# =============================================================================

def get_requested_service_terms(question: str) -> str:
    """Extract service category terms from question."""
    question_lower = question.lower()
    matched_terms = [
        term
        for term in SERVICE_CATEGORY_TERMS
        if term in question_lower
    ]

    if matched_terms:
        return " ".join(sorted(set(matched_terms)))

    return "packaging sterilization logistics quality warehousing quotation rates"


def build_service_vendor_search_query(question: str) -> str:
    """Build optimized search query for Tavily."""
    location = extract_location_hint(question)
    service_terms = get_requested_service_terms(question)
    location_text = f" near {location}" if location else ""

    return (
        f"{service_terms} service cost vendor supplier quotation rate contact"
        f"{location_text} {question}"
    )


def is_service_related_search_result(result: dict) -> bool:
    """Filter search results for service-related content."""
    result_text = " ".join(
        [
            result.get("title", ""),
            result.get("content", ""),
            result.get("url", ""),
        ]
    ).lower()

    service_markers = [
        "service",
        "cost",
        "quotation",
        "quote",
        "rate",
        "packaging",
        "sterilization",
        "logistics",
        "quality",
        "warehousing",
        "warehouse",
        "supplier",
        "vendor",
    ]
    unrelated_markers = [
        "electricity",
        "power.delhi.gov",
        "railway",
        "cement",
        "pipe",
        "fitting",
        "construction",
    ]

    has_service_marker = any(marker in result_text for marker in service_markers)
    has_unrelated_marker = any(marker in result_text for marker in unrelated_markers)

    return has_service_marker and not has_unrelated_marker


# =============================================================================
# ANSWER BUILDING FUNCTIONS
# =============================================================================

def build_web_answer(question: str) -> tuple[str, list[dict]]:
    """Build answer from web search results."""
    search_query = build_service_vendor_search_query(question)
    results = search_tavily(search_query)

    if not results:
        return "I could not find relevant web results for that question.", []

    table_rows = []

    service_results = [
        result
        for result in results
        if is_service_related_search_result(result)
    ]

    if not service_results:
        return (
            "I found web results, but they did not look related to service-cost vendors, "
            "quotations, rates, packaging, sterilization, logistics, quality, warehousing, or benchmarks. "
            "Try adding a specific service category and location."
        ), []

    for result in service_results[:5]:
        result_text = " ".join(
            [
                result.get("title", ""),
                result.get("content", ""),
                result.get("url", ""),
            ]
        )

        table_rows.append(
            {
                "title": result.get("title", ""),
                "url": result.get("url", ""),
                "contact_numbers_found": extract_phone_numbers(result_text) or "Not found in search result",
                "reliability": get_source_reliability(result),
                "snippet": result.get("content", ""),
            }
        )

    answer = (
        "Here are the top web results I found. Contact numbers are shown only when they appear "
        "in the search result text. Verify each vendor directly before making a decision."
    )

    return answer, table_rows


def _list_available_vendors(csv_dataframes: list) -> tuple[str, list[dict]]:
    """List all available vendors from uploaded CSV files."""
    vendor_names = [get_vendor_name(file_name) for file_name, _ in csv_dataframes]
    answer = "Available vendors are: " + ", ".join(vendor_names) + "."

    return answer, [
        {
            "vendor": get_vendor_name(file_name),
            "file": file_name,
        }
        for file_name, _ in csv_dataframes
    ]


def _explain_vendor_choice(question_lower: str) -> Optional[tuple[str, list]]:
    """Explain why a specific vendor was selected."""
    previous_best = st.session_state.get("last_best_option")
    if not previous_best or not any(term in question_lower for term in REASON_TERMS):
        return None

    answer = (
        f"{previous_best['file']} was selected because it had the lowest total service cost "
        f"for {previous_best['quantity']} units: {previous_best['total_cost']}."
    )

    return answer, []


def _get_specific_rate(
    question: str,
    question_lower: str,
    csv_dataframes: list,
    answer_quantity: int,
) -> tuple[str, list[dict]]:
    """Get specific rate for requested service type."""
    requested_rate = next(
        (rate_name for rate_name in SERVICE_RATE_NAMES if rate_name in question_lower),
        None,
    )

    if not requested_rate:
        return None, []

    vendor_matches = find_vendor_matches(question, csv_dataframes)
    selected_dataframes = vendor_matches or csv_dataframes
    table_rows = []

    for file_name, df in selected_dataframes:
        row = get_shipment_category(df, answer_quantity)
        rate_value = get_rate_value(row, requested_rate)

        if rate_value is None:
            raise KeyError(f"{requested_rate}_rate")

        table_rows.append(
            {
                "vendor": get_vendor_name(file_name),
                "shipment_category": row.get("shipment_category", "N/A"),
                f"{requested_rate}_rate": rate_value,
            }
        )

    if vendor_matches:
        answer = (
            f"The {requested_rate} cost for {answer_quantity} units is shown below "
            f"for the matched vendor."
        )
    elif "vendor" in question_lower:
        answer = (
            "I could not find that specific vendor in the uploaded CSVs. "
            f"I do not see a matching vendor name or `vendor_id` value, so here are the {requested_rate} rates for all uploaded vendors."
        )
    else:
        answer = (
            f"Here are the {requested_rate} rates for {answer_quantity} units "
            "from the uploaded vendors."
        )

    return answer, table_rows


def _compare_factors(
    question_lower: str,
    csv_dataframes: list,
    answer_quantity: int,
) -> tuple[str, list[dict]]:
    """Handle comparison factor questions."""
    if not (
        any(term in question_lower for term in COMPARISON_FACTOR_TERMS)
        and any(term in question_lower for term in COMPARE_OPTION_TERMS)
    ):
        return None, []

    table_rows = build_comparison_factor_rows(csv_dataframes, answer_quantity)

    answer = (
        f"For this comparison at {answer_quantity} units, I consider the matching shipment "
        "category and these service-cost factors: packaging, sterilization, logistics, "
        "quality, and warehousing. The total cost is calculated from those factor rates "
        "for each uploaded vendor."
    )

    return answer, table_rows


def _find_best_option(
    question_lower: str,
    csv_dataframes: list,
    answer_quantity: int,
) -> tuple[str, list[dict]]:
    """Find best/cheapest option among vendors."""
    is_best_question = any(
        term in question_lower
        for term in (
            BEST_CHEAPEST_TERMS
            + BEST_FOR_QUANTITY_TERMS
            + QUANTITY_CHANGE_TERMS
        )
    )

    if not is_best_question:
        return None, []

    costs = calculate_uploaded_costs(csv_dataframes, answer_quantity)
    sorted_costs = sorted(costs, key=lambda item: item["total_cost"])
    best_option = sorted_costs[0]

    answer = (
        f"The better option for {answer_quantity} units is **{best_option['file']}** "
        f"with a total service cost of **{best_option['total_cost']}** "
        f"in the **{best_option['shipment_category']}** shipment category."
    )

    st.session_state["last_best_option"] = {
        **best_option,
        "quantity": answer_quantity,
    }

    return answer, sorted_costs


def build_structured_answer(
    question: str,
    csv_dataframes: list,
    quantity: int,
) -> tuple[str, list[dict]]:
    """Build structured answer from CSV data."""
    answer_quantity = get_answer_quantity(question, quantity)
    question_lower = question.lower()
    table_rows = []

    if not is_service_cost_question(question):
        return (
            "I can help only with service-cost topics such as vendors, quotations, "
            "rates, packaging, sterilization, logistics, quality, warehousing, and benchmarks.",
            [],
        )

    if should_use_web_search(question):
        validation_error = validate_web_search_question(question)

        if validation_error:
            return validation_error, []

        return build_web_answer(question)

    if any(term in question_lower for term in AVAILABLE_VENDOR_TERMS):
        return _list_available_vendors(csv_dataframes)

    reason_answer = _explain_vendor_choice(question_lower)
    if reason_answer:
        return reason_answer

    rate_answer, rate_rows = _get_specific_rate(
        question, question_lower, csv_dataframes, answer_quantity
    )
    if rate_answer:
        return rate_answer, rate_rows

    factor_answer, factor_rows = _compare_factors(
        question_lower, csv_dataframes, answer_quantity
    )
    if factor_answer:
        return factor_answer, factor_rows

    best_answer, best_rows = _find_best_option(
        question_lower, csv_dataframes, answer_quantity
    )
    if best_answer:
        return best_answer, best_rows

    answer = (
        "I can answer questions about available vendors, best option, total cost comparison, "
        "and individual rates like packaging, sterilization, logistics, quality, or warehousing."
    )

    return answer, []


def build_uploaded_file_rag_answer(
    question: str,
    csv_dataframes: list,
    rag_chunks: list,
    quantity: int,
) -> tuple[str, list[dict]]:
    """Build answer using RAG pipeline."""
    table_rows = []
    structured_answer = None

    if csv_dataframes and should_use_structured_answer(question):
        structured_answer, table_rows = build_structured_answer(
            question,
            csv_dataframes,
            quantity,
        )

        if structured_answer:
            return structured_answer, table_rows

    context_chunks = retrieve_uploaded_context(question, rag_chunks)
    answer = build_gemini_rag_answer(
        question,
        context_chunks,
        quantity,
        structured_answer=structured_answer,
    )

    return answer, table_rows


# =============================================================================
# STREAMLIT UI
# =============================================================================

st.set_page_config(
    page_title="Service Costing RAG",
    layout="wide"
)

st.title("Service Costing RAG")

st.divider()

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

if "tavily_search_count" not in st.session_state:
    st.session_state["tavily_search_count"] = 0

if "calculation_results" not in st.session_state:
    st.session_state["calculation_results"] = []

if "calculation_context" not in st.session_state:
    st.session_state["calculation_context"] = None

if "costing_engine_context_error" not in st.session_state:
    st.session_state["costing_engine_context_error"] = None

uploaded_files = st.file_uploader(
    "Upload CSV or PDF",
    type=["csv", "pdf"],
    accept_multiple_files=True
)

csv_dataframes = []
rag_chunks = []

if uploaded_files:
    st.success(
        f"Uploaded {len(uploaded_files)} file(s)"
    )

    for uploaded_file in uploaded_files:
        st.write(f"Uploaded: {uploaded_file.name}")

        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
            csv_dataframes.append((uploaded_file.name, df))
            rag_chunks.extend(dataframe_to_chunks(uploaded_file.name, df))

            st.subheader(f"CSV Preview: {uploaded_file.name}")
            st.dataframe(df)

        elif uploaded_file.name.lower().endswith(".pdf"):
            rag_chunks.extend(
                pdf_to_chunks(uploaded_file.name, uploaded_file.getvalue())
            )

quantity = st.number_input(
    "Enter Product Quantity",
    min_value=1,
    value=100
)

current_calculation_context = (
    tuple(uploaded_file.name for uploaded_file in uploaded_files or []),
    quantity,
)

if st.session_state["calculation_context"] != current_calculation_context:
    st.session_state["calculation_results"] = []
    st.session_state["calculation_context"] = current_calculation_context

if csv_dataframes:
    try:
        rag_chunks.extend(build_costing_engine_chunks(csv_dataframes, quantity))
        st.session_state["costing_engine_context_error"] = None
    except (KeyError, ValueError) as error:
        st.session_state["costing_engine_context_error"] = str(error)

if st.session_state["costing_engine_context_error"]:
    st.warning(
        "The uploaded files were parsed, but deterministic costing context could not be added "
        f"before embeddings: {st.session_state['costing_engine_context_error']}"
    )

if st.button("Calculate Service Cost"):
    if not csv_dataframes:
        st.session_state["calculation_results"] = []
        st.error(
            "Upload at least one CSV rate card before calculating. PDF uploads are shown, but PDF costing extraction is not implemented yet."
        )
    else:
        try:
            st.session_state["calculation_results"] = calculate_uploaded_costs(
                csv_dataframes,
                quantity,
            )
        except KeyError as error:
            st.session_state["calculation_results"] = []
            st.error(
                f"Missing required column {error}."
            )
        except ValueError as error:
            st.session_state["calculation_results"] = []
            st.error(
                str(error)
            )

for result in st.session_state["calculation_results"]:
    st.success(
        f"{result['file']}: Total service cost for {quantity} units is {result['total_cost']}"
    )

st.subheader("RAG Chat")

for message in st.session_state["chat_history"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask about service costs, vendors, rates, or nearby suppliers")

if question:
    st.session_state["chat_history"].append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        if not is_service_cost_question(question):
            answer = (
                "I can help only with service-cost topics such as vendors, quotations, "
                "rates, packaging, sterilization, logistics, quality, warehousing, and benchmarks."
            )
            st.warning(answer)
        elif not rag_chunks and not should_use_web_search(question):
            answer = "Upload at least one CSV or PDF before asking this service-cost question."
            st.error(answer)
        else:
            try:
                if should_use_web_search(question):
                    answer, costs = build_structured_answer(question, csv_dataframes, quantity)
                else:
                    answer, costs = build_uploaded_file_rag_answer(
                        question,
                        csv_dataframes,
                        rag_chunks,
                        quantity,
                    )
                st.write(answer)
                if costs:
                    results_df = pd.DataFrame(costs)

                    if "total_cost" in results_df.columns:
                        results_df = results_df.sort_values("total_cost")

                    st.dataframe(results_df)
            except KeyError as error:
                answer = f"Missing required column {error}."
                st.error(answer)
            except ValueError as error:
                answer = str(error)
                st.error(answer)
            except requests.RequestException as error:
                answer = f"Tavily search failed: {error}"
                st.error(answer)

    st.session_state["chat_history"].append(
        {
            "role": "assistant",
            "content": answer,
        }
    )
