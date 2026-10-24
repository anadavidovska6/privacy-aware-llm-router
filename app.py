
import itertools
import time

import streamlit as st

from src.logger import log_event
from src.router import route_question
from src.rag import index_documents, ask_question, retrieve_documents, filter_results
from src.privacy import detect_pii
from src.complexity import analyze_complexity
from src.local_llm import warmup_local
from src.embeddings import warmup_embeddings


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Enterprise Knowledge Assistant")
st.write("Ask questions about the company's internal documents.")

st.divider()


# --------------------------------------------------
# MODEL WARM-UP (once per app start)
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading local models...")
def warm_up_models():
    # Without this the first question waits ~25 s for Ollama
    # to load the models from disk.
    try:
        warmup_embeddings()
        warmup_local()
    except Exception as error:
        st.warning(f"Could not preload local models: {error}")


warm_up_models()


# --------------------------------------------------
# DOCUMENT INDEXING
# --------------------------------------------------

st.subheader("📂 Knowledge Base")

if st.button("Index Documents", type="secondary"):
    try:
        with st.spinner("Indexing company documents..."):
            index_documents()

        st.success("Documents indexed successfully.")

    except Exception as error:
        st.error(f"Document indexing failed: {error}")


st.divider()


# --------------------------------------------------
# QUESTION INPUT
# --------------------------------------------------

st.subheader("💬 Ask a Question")

question = st.text_area(
    "Enter your question:",
    placeholder="Example: What is the company's annual leave policy?",
    height=120
)

ask_button = st.button(
    "Ask Assistant",
    type="primary",
    disabled=not question.strip()
)


# --------------------------------------------------
# QUESTION PROCESSING
# --------------------------------------------------

if ask_button:
    start_time = time.perf_counter()

    privacy_result = {}
    complexity_result = {}
    routing_result = {}

    selected_model = ""
    actual_model = ""
    answer = ""
    sources = []

    evidence_count = 0
    fallback_used = False
    cloud_error_message = ""

    try:
        # ------------------------------------------
        # 1. PRIVACY ANALYSIS
        # ------------------------------------------

        st.subheader("🔐 Privacy Analysis")

        privacy_result = detect_pii(question)

        privacy_risk = privacy_result.get("risk_level", "unknown")
        contains_pii = privacy_result.get("contains_pii", False)

        if contains_pii:
            st.warning("Potential personally identifiable information detected.")
        else:
            st.success("No common PII patterns detected.")

        st.write(f"Privacy risk: **{privacy_risk}**")


        # ------------------------------------------
        # 2. COMPLEXITY ANALYSIS
        # ------------------------------------------

        st.subheader("🧠 Complexity Analysis")

        complexity_result = analyze_complexity(question)

        complexity_level = complexity_result.get(
            "complexity_level",
            "unknown"
        )

        complexity_score = complexity_result.get("score", 0)
        complexity_reasons = complexity_result.get("reasons", [])

        st.write(f"Complexity level: **{complexity_level}**")
        st.write(f"Complexity score: **{complexity_score}**")

        if complexity_reasons:
            st.write("Reasons:")
            for reason in complexity_reasons:
                st.write(f"- {reason}")


        # ------------------------------------------
        # 3. RAG RETRIEVAL
        # ------------------------------------------

        st.subheader("📚 Knowledge Retrieval")

        with st.spinner("Searching relevant documents..."):
            retrieval_results = retrieve_documents(question)

        filtered_retrieval_results = filter_results(retrieval_results)
        filtered_texts = filtered_retrieval_results["documents"][0]
        filtered_sources = filtered_retrieval_results["metadatas"][0]
        evidence_count = len(filtered_texts)

        # За калибрација на прагот: покажи ги дистанците на сите вратени парчиња
        all_distances = retrieval_results.get("distances", [[]])[0] or []
        st.caption("Distances: " + ", ".join(f"{d:.3f}" for d in all_distances))

        st.write(f"Relevant documents: **{evidence_count}**")


        if evidence_count == 0:
            st.warning(
                "No sufficiently relevant documents were found. "
                "The assistant will not generate an answer."
            )


        # ------------------------------------------
        # 4. ROUTING DECISION
        # ------------------------------------------

        st.subheader("🔀 Routing Decision")

        routing_result = route_question(
            privacy_result,
            complexity_result,
            evidence_count
        )

        selected_model = routing_result.get(
            "model",
            "Local (Ollama)"
        )

        actual_model = selected_model

        routing_reason = routing_result.get(
            "reason",
            "Default routing decision."
        )

        st.write(f"Selected model: **{selected_model}**")
        st.write(f"Reason: {routing_reason}")


        # ------------------------------------------
        # 5. GENERATE ANSWER + FALLBACK
        # ------------------------------------------


        st.subheader("🤖 Assistant Response")

        cloud_latency_seconds = 0.0
        fallback_latency_seconds = 0.0

        st.markdown("### Answer")
        answer_box = st.container()

        def answer_locally():
            # Streams the answer so the first words appear
            # as soon as the local model starts writing.
            with st.spinner("Generating answer using Local (Ollama)..."):
                local_answer, local_sources = ask_question(
                    question,
                    "Local (Ollama)",
                    filtered_retrieval_results,
                    stream=True
                )

                if isinstance(local_answer, str):
                    answer_box.write(local_answer)
                    return local_answer, local_sources

                first_piece = next(local_answer, "")

            streamed = answer_box.write_stream(
                itertools.chain([first_piece], local_answer)
            )
            return streamed, local_sources

        if selected_model == "Cloud (Gemini)":
            cloud_start = time.perf_counter()

            try:
                with st.spinner("Generating answer using Cloud (Gemini)..."):
                    answer, sources = ask_question(
                        question,
                        selected_model,
                        filtered_retrieval_results
                    )

                cloud_latency_seconds = round(
                    time.perf_counter() - cloud_start, 2
                )

                answer_box.write(answer)

            except Exception as error:
                cloud_latency_seconds = round(
                    time.perf_counter() - cloud_start, 2
                )

                cloud_error_message = str(error)[:300]

                st.warning(
                    "Cloud processing failed. "
                    "Switching to the local model. "
                    f"Reason: {cloud_error_message}"
                )

                actual_model = "Local (Ollama)"
                fallback_used = True

                fallback_start = time.perf_counter()

                answer, sources = answer_locally()

                fallback_latency_seconds = round(
                    time.perf_counter() - fallback_start, 2
                )

        else:
            answer, sources = answer_locally()

        if selected_model == "Cloud (Gemini)":
            st.caption(
                f"Cloud attempt: {cloud_latency_seconds} seconds"
            )

        if fallback_used:
            st.caption(
                f"Local fallback: {fallback_latency_seconds} seconds"
            )



        # ------------------------------------------
        # 6. MODEL INFORMATION
        # ------------------------------------------

        st.info(
            f"Selected model: {selected_model}  \n"
            f"Model used: {actual_model}  \n"
            f"Fallback used: {'Yes' if fallback_used else 'No'}"
        )


        # ------------------------------------------
        # 7. LOGGING
        # ------------------------------------------

        latency_seconds = round(
            time.perf_counter() - start_time,
            2
        )

        source_names = [
            source.get("source", "")
            for source in sources
            if isinstance(source, dict)
        ]

        log_event({
            "privacy_risk": privacy_result.get("risk_level", ""),
            "complexity_level": complexity_result.get(
                "complexity_level",
                ""
            ),
            "complexity_score": complexity_result.get("score", 0),
            "evidence_count": evidence_count,
            "selected_model": selected_model,
            "actual_model": actual_model,
            "routing_reason": routing_result.get("reason", ""),
            "fallback_used": fallback_used,
            "fallback_reason": cloud_error_message,
            "latency_seconds": latency_seconds,
            "status": "success",
            "sources": source_names
        })


        # ------------------------------------------
        # 8. RESPONSE TIME
        # ------------------------------------------

        st.caption(f"Response time: {latency_seconds} seconds")


        # ------------------------------------------
        # 9. DISPLAY SOURCES
        # ------------------------------------------

        st.markdown("### 📄 Sources")

        if sources:
            unique_sources = list(
                dict.fromkeys(
                    source.get("source", "Unknown source")
                    for source in sources
                    if isinstance(source, dict)
                )
            )

            for source_name in unique_sources:
                st.write(f"- {source_name}")
        else:
            st.write("No source documents were returned.")


    # ----------------------------------------------
    # 10. ERROR HANDLING AND ERROR LOGGING
    # ----------------------------------------------

    except Exception as error:
        latency_seconds = round(
            time.perf_counter() - start_time,
            2
        )

        st.error(f"An error occurred: {error}")

        source_names = [
            source.get("source", "")
            for source in sources
            if isinstance(source, dict)
        ]

        try:
            log_event({
                "privacy_risk": privacy_result.get("risk_level", ""),
                "complexity_level": complexity_result.get(
                    "complexity_level",
                    ""
                ),
                "complexity_score": complexity_result.get("score", 0),
                "evidence_count": evidence_count,
                "selected_model": selected_model,
                "actual_model": actual_model,
                "routing_reason": routing_result.get("reason", ""),
                "fallback_used": fallback_used,
                "fallback_reason": cloud_error_message,
                "latency_seconds": latency_seconds,
                "status": "error",
                "sources": source_names
            })

        except Exception as logging_error:
            st.warning(f"Could not write error log: {logging_error}")