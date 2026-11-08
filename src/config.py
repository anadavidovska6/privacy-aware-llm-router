"""All tunable settings of the router in one place."""

# --------------------------------------------------
# ROUTING FLAGS
# --------------------------------------------------

# When True, questions with personal data go to the cloud with the
# data replaced by placeholders. When False, they stay local
# (the behavior before masking, kept for the evaluation).
ALLOW_MASKED_CLOUD = True

# When True, Macedonian questions go to the cloud, because the local
# model gives poor Macedonian answers.
ROUTE_MK_TO_CLOUD = True

# When True, local answers are checked by src/verification.py. A failed
# answer goes to the cloud when the routing rules allow it; otherwise
# it is shown with a warning.
VERIFY_LOCAL = True


# --------------------------------------------------
# PERSONAL DATA
# --------------------------------------------------

# Words that functional (team or role) mailboxes are made of. An e-mail
# address is not personal data when every word of its local part is in
# this list, e.g. incident-response@, LeaveSupport@, it_help@. Anything
# else, such as marko@ or ana.petreska@, is treated as a person.
# Joined words without a separator must be listed whole.
ROLE_MAILBOX_WORDS = {
    "abuse", "accounting", "admin", "ap", "audit", "auditchair", "benefits",
    "billing", "careers", "clo", "comp", "compliance", "contact", "dpo",
    "employment", "ethics", "expenses", "finance", "gitlab", "help",
    "helpdesk", "hr", "incident", "info", "invoices", "it", "jobs",
    "laptop", "leave", "leaves", "legal", "no", "noreply", "nonuspayroll",
    "office", "operations", "panic", "payroll", "people", "press", "privacy",
    "procurement", "recovery", "relations", "reply", "reports", "response",
    "sales", "security", "support", "team", "teammemberrelations", "travel",
    "uspayroll",
}


# --------------------------------------------------
# CHUNKING AND INDEXING
# --------------------------------------------------

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
BATCH_SIZE = 16           # chunks per embedding call

# Files not listed in data/document_labels.json get this label.
DEFAULT_SENSITIVITY = "internal"


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

TOP_K = 3
LOCAL_MAX_CHUNKS = 2      # помалку контекст = побрз локален одговор
LOCAL_MAX_CHUNKS_COMPLEX = 3  # for medium and high complexity questions

# Cosine distance (0 = идентично). ПРЕКАЛИБРИРАЈ по првиот тест со bge-m3:
# постави го помеѓу дистанците на релевантни и нерелевантни прашања.
RELEVANCE_THRESHOLD = 0.55
RELATIVE_MARGIN = 0.12    # задржи само парчиња блиски до најдоброто

# When True, embedding search is combined with BM25 keyword search
# (Reciprocal Rank Fusion) and "Член N" / "Article N" questions put
# chunks of that article first. When False, only embeddings are used
# (the behavior before hybrid retrieval, kept for the evaluation).
HYBRID_RETRIEVAL = True

RETRIEVAL_CANDIDATES = 20  # candidates from each method before fusion
RRF_K = 60                 # standard Reciprocal Rank Fusion constant

# Weights of the two rankings in the fusion. BM25 only matches chunks in
# the question's language, so it must not outvote the embeddings.
VECTOR_WEIGHT = 1.0
KEYWORD_WEIGHT = 0.5

# A BM25 result enters the fusion only from this score on, or when it
# contains a number from the question (amounts, "Член 5"). Macedonian
# questions score at most ~7 on unrelated Macedonian chunks.
BM25_MIN_SCORE = 10.0

# A BM25 match at least this strong passes the relevance filter even
# when its distance does not. Calibrated on the current documents:
# off-topic questions score below 5, exact matches 16 and more.
BM25_STRONG_SCORE = 12.0


# --------------------------------------------------
# COMPLEXITY
# --------------------------------------------------

# Minimum complexity score for each level (below medium = low).
HIGH_COMPLEXITY_SCORE = 4
MEDIUM_COMPLEXITY_SCORE = 2
