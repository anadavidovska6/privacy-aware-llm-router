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

# Cosine distance (0 = идентично). ПРЕКАЛИБРИРАЈ по првиот тест со bge-m3:
# постави го помеѓу дистанците на релевантни и нерелевантни прашања.
RELEVANCE_THRESHOLD = 0.55
RELATIVE_MARGIN = 0.12    # задржи само парчиња блиски до најдоброто


# --------------------------------------------------
# COMPLEXITY
# --------------------------------------------------

# Minimum complexity score for each level (below medium = low).
HIGH_COMPLEXITY_SCORE = 4
MEDIUM_COMPLEXITY_SCORE = 2
