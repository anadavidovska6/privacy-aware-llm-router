
import itertools
import time

import streamlit as st

from src.logger import log_event
from src.router import (
    route_question,
    cloud_escalation,
    CLOUD_MODEL,
    LOCAL_MODEL,
    NO_MODEL,
)
from src.language import detect_language
from src.rag import (
    index_documents,
    prepare_prompt,
    generate_answer,
    retrieve_documents,
    filter_results,
    get_chunk_sensitivity,
    max_sensitivity,
)
from src.config import HYBRID_RETRIEVAL, VERIFY_LOCAL
from src.verification import verify_prepared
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
    routing_reason = ""

    selected_model = ""
    actual_model = ""
    answer = ""
    sources = []

    evidence_count = 0
    context_sensitivity = ""       # of the context sent to the model
    retrieved_sensitivity = ""     # of every relevant chunk retrieved
    excluded_confidential = 0
    masked_entities = 0
    fallback_used = False
    cloud_error_message = ""
    verification_passed = ""       # empty when no answer was verified
    verification_failures = []
    escalated = False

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

        # Most relevant chunk first; the router checks the top chunk and
        # counts the confidential ones left out of a cloud context.
        chunk_sensitivities = [
            get_chunk_sensitivity(source) for source in filtered_sources
        ]
        retrieved_sensitivity = max_sensitivity(filtered_sources)
        # Lowered below if confidential chunks are left out of the cloud context.
        context_sensitivity = retrieved_sensitivity

        # За калибрација на прагот: покажи ги сите вратени парчиња,
        # по редослед на рангирање, и со кој метод се најдени.
        kept_ids = set(filtered_retrieval_results.get("ids", [[]])[0])
        retrieved_rows = []
        for index, chunk_id in enumerate(retrieval_results["ids"][0]):
            metadata = retrieval_results["metadatas"][0][index] or {}
            page = metadata.get("page")
            retrieved_rows.append({
                "rank": index + 1,
                "source": metadata.get("source", "") + (f", p. {page}" if page else ""),
                "found by": retrieval_results["methods"][0][index],
                "distance": round(retrieval_results["distances"][0][index], 3),
                "BM25": round(retrieval_results["keyword_scores"][0][index], 1),
                "article match": retrieval_results["article_match"][0][index],
                "sensitivity": get_chunk_sensitivity(metadata),
                "kept": chunk_id in kept_ids,
            })

        retrieval_mode = "hybrid" if HYBRID_RETRIEVAL else "vector only"
        with st.expander(f"Retrieved chunks ({retrieval_mode})"):
            st.dataframe(retrieved_rows, hide_index=True)

        st.write(f"Relevant documents: **{evidence_count}**")

        if retrieved_sensitivity:
            st.write(f"Retrieved sensitivity: **{retrieved_sensitivity}**")


        if evidence_count == 0:
            st.warning(
                "No sufficiently relevant documents were found. "
                "The assistant will not generate an answer."
            )


        # ------------------------------------------
        # 4. ROUTING DECISION
        # ------------------------------------------

        st.subheader("🔀 Routing Decision")

        decision = route_question(
            chunk_sensitivities=chunk_sensitivities,
            privacy_risk=privacy_risk,
            language=detect_language(question),
            complexity_level=complexity_level
        )

        selected_model = decision.model
        actual_model = selected_model
        routing_reason = decision.reason
        excluded_confidential = decision.excluded_confidential

        st.write(f"Selected model: **{selected_model}**")
        st.write(f"Reason: {routing_reason}")

        # Filled once the cloud prompt is built, so it shows
        # exactly what leaves the machine.
        cloud_prompt_box = st.container()


        # ------------------------------------------
        # 5. GENERATE ANSWER + FALLBACK + VERIFICATION
        # ------------------------------------------


        st.subheader("🤖 Assistant Response")

        cloud_latency_seconds = 0.0
        fallback_latency_seconds = 0.0

        st.markdown("### Answer")
        answer_box = st.container()

        def answer_locally():
            # Streams the answer so the first words appear
            # as soon as the local model starts writing.
            with st.spinner(f"Generating answer using {LOCAL_MODEL}..."):
                local_prompt = prepare_prompt(
                    question,
                    LOCAL_MODEL,
                    filtered_retrieval_results,
                    complexity_level=complexity_level
                )
                local_answer = generate_answer(
                    local_prompt,
                    LOCAL_MODEL,
                    stream=True
                )

                if isinstance(local_answer, str):
                    answer_box.write(local_answer)
                    return local_answer, local_prompt

                first_piece = next(local_answer, "")

            streamed = answer_box.write_stream(
                itertools.chain([first_piece], local_answer)
            )
            return streamed, local_prompt

        def prepare_cloud_prompt(cloud_decision, box):
            # Shows exactly what leaves the machine.
            cloud_prompt = prepare_prompt(
                question,
                CLOUD_MODEL,
                filtered_retrieval_results,
                mask_pii=cloud_decision.use_masking
            )

            with box:
                if cloud_prompt["excluded_sources"]:
                    st.write("Excluded from cloud context:")
                    for source in cloud_prompt["excluded_sources"]:
                        name = source.get("source", "Unknown source")
                        page = source.get("page")
                        location = f", page {page}" if page else ""
                        st.write(
                            f"- {name}{location} — `confidential`, kept local"
                        )

                    st.write(
                        "Context sensitivity sent to cloud: "
                        f"**{max_sensitivity(cloud_prompt['sources'])}** "
                        f"(retrieved: {retrieved_sensitivity})"
                    )

                if cloud_prompt["user_prompt"]:
                    if cloud_prompt["masked"]:
                        st.write(
                            "Masked before sending: "
                            f"**{len(cloud_prompt['mapping'])}** entities"
                        )

                    with st.expander("Text sent to Gemini"):
                        st.caption("System prompt")
                        st.code(
                            cloud_prompt["system_prompt"],
                            language=None,
                            wrap_lines=True
                        )
                        st.caption("User prompt")
                        st.code(
                            cloud_prompt["user_prompt"],
                            language=None,
                            wrap_lines=True
                        )

            return cloud_prompt

        def show_verification(result):
            if result.passed:
                answer_box.caption("Verification passed.")
            else:
                answer_box.warning(
                    "Answer failed verification: "
                    + "; ".join(result.failures)
                )

        if selected_model == NO_MODEL:
            # No relevant evidence: answer without calling any model.
            answer = decision.answer
            answer_box.write(answer)

        elif selected_model == CLOUD_MODEL:
            cloud_start = time.perf_counter()

            try:
                cloud_prompt = prepare_cloud_prompt(decision, cloud_prompt_box)
                masked_entities = len(cloud_prompt["mapping"])

                if cloud_prompt["excluded_sources"]:
                    context_sensitivity = max_sensitivity(cloud_prompt["sources"])

                with st.spinner(f"Generating answer using {CLOUD_MODEL}..."):
                    # The answer comes back with the real values restored.
                    answer = generate_answer(cloud_prompt, selected_model)
                    sources = cloud_prompt["sources"]

                cloud_latency_seconds = round(
                    time.perf_counter() - cloud_start, 2
                )

                answer_box.write(answer)

                # Cloud answers are only checked and logged, never escalated.
                verification = verify_prepared(answer, question, cloud_prompt)
                verification_passed = verification.passed
                verification_failures = verification.failures
                show_verification(verification)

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

                actual_model = LOCAL_MODEL
                fallback_used = True

                # The local model gets the original, unmasked text
                # and may use every chunk, confidential ones included.
                context_sensitivity = retrieved_sensitivity

                fallback_start = time.perf_counter()

                answer, local_prompt = answer_locally()
                sources = local_prompt["sources"]

                fallback_latency_seconds = round(
                    time.perf_counter() - fallback_start, 2
                )

                # The cloud just failed, so a failed check only warns.
                if VERIFY_LOCAL:
                    verification = verify_prepared(answer, question, local_prompt)
                    verification_passed = verification.passed
                    verification_failures = verification.failures
                    show_verification(verification)

        else:
            answer, local_prompt = answer_locally()
            sources = local_prompt["sources"]

            if VERIFY_LOCAL:
                verification = verify_prepared(answer, question, local_prompt)
                verification_passed = verification.passed
                verification_failures = verification.failures
                reasons = "; ".join(verification.failures)

                # None when the routing rules keep the question local,
                # e.g. when the most relevant document is confidential.
                escalation = None
                if not verification.passed:
                    escalation = cloud_escalation(
                        chunk_sensitivities=chunk_sensitivities,
                        privacy_risk=privacy_risk
                    )

                if verification.passed:
                    show_verification(verification)

                elif escalation is None:
                    answer_box.warning(
                        f"Local answer failed verification: {reasons}. "
                        "The routing rules do not allow the cloud model "
                        "for this question, so the local answer is kept."
                    )

                else:
                    answer_box.warning(
                        f"Local answer failed verification: {reasons}. "
                        "Asking cloud model…"
                    )
                    cloud_start = time.perf_counter()

                    try:
                        cloud_prompt = prepare_cloud_prompt(escalation, answer_box)

                        with st.spinner(f"Generating answer using {CLOUD_MODEL}..."):
                            cloud_answer = generate_answer(cloud_prompt, CLOUD_MODEL)

                    except Exception as error:
                        cloud_error_message = str(error)[:300]
                        answer_box.warning(
                            "Cloud model failed, keeping the local answer. "
                            f"Reason: {cloud_error_message}"
                        )

                    else:
                        escalated = True
                        actual_model = CLOUD_MODEL
                        routing_reason = f"{routing_reason} {escalation.reason}"
                        excluded_confidential = escalation.excluded_confidential
                        masked_entities = len(cloud_prompt["mapping"])
                        context_sensitivity = max_sensitivity(cloud_prompt["sources"])
                        answer = cloud_answer
                        sources = cloud_prompt["sources"]

                        answer_box.markdown(f"**Answer from {CLOUD_MODEL}:**")
                        answer_box.write(answer)

                        cloud_verification = verify_prepared(
                            answer, question, cloud_prompt
                        )
                        verification_passed = cloud_verification.passed
                        verification_failures = (
                            [f"local: {f}" for f in verification.failures]
                            + [f"cloud: {f}" for f in cloud_verification.failures]
                        )
                        show_verification(cloud_verification)

                    cloud_latency_seconds = round(
                        time.perf_counter() - cloud_start, 2
                    )

        if cloud_latency_seconds:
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
            f"Fallback used: {'Yes' if fallback_used else 'No'}  \n"
            f"Escalated after failed verification: {'Yes' if escalated else 'No'}"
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
            "context_sensitivity": context_sensitivity,
            "retrieved_sensitivity": retrieved_sensitivity,
            "excluded_confidential": excluded_confidential,
            "masked_entities": masked_entities,
            "complexity_level": complexity_result.get(
                "complexity_level",
                ""
            ),
            "complexity_score": complexity_result.get("score", 0),
            "evidence_count": evidence_count,
            "selected_model": selected_model,
            "actual_model": actual_model,
            "routing_reason": routing_reason,
            "fallback_used": fallback_used,
            "fallback_reason": cloud_error_message,
            "verification_passed": verification_passed,
            "verification_failures": verification_failures,
            "escalated": escalated,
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
            # One line per file, with the highest sensitivity
            # of its chunks that were used.
            chunks_by_source = {}
            for source in sources:
                if isinstance(source, dict):
                    name = source.get("source", "Unknown source")
                    chunks_by_source.setdefault(name, []).append(source)

            for source_name, chunks in chunks_by_source.items():
                st.write(f"- {source_name} — `{max_sensitivity(chunks)}`")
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
                "context_sensitivity": context_sensitivity,
                "retrieved_sensitivity": retrieved_sensitivity,
                "excluded_confidential": excluded_confidential,
                "masked_entities": masked_entities,
                "complexity_level": complexity_result.get(
                    "complexity_level",
                    ""
                ),
                "complexity_score": complexity_result.get("score", 0),
                "evidence_count": evidence_count,
                "selected_model": selected_model,
                "actual_model": actual_model,
                "routing_reason": routing_reason,
                "fallback_used": fallback_used,
                "fallback_reason": cloud_error_message,
                "verification_passed": verification_passed,
                "verification_failures": verification_failures,
                "escalated": escalated,
                "latency_seconds": latency_seconds,
                "status": "error",
                "sources": source_names
            })

        except Exception as logging_error:
            st.warning(f"Could not write error log: {logging_error}")