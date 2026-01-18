import io
from typing import Dict, List

import pandas as pd
from PIL import Image
import streamlit as st

from core.utils import clean_text
from ingestion.ingest_meme import ingest_meme
from ingestion.ingest_text import ingest_text
from memory.decay import apply_decay
from models.claim_extractor import extract_claims
from models.image_embedder import get_image_embedder
from models.ocr import extract_text
from models.stance_classifier import classify_stance_with_scores
from models.text_embedder import get_text_embedder
from qdrant_store.collections import CLAIMS_COLLECTION, EVIDENCE_COLLECTION, MEDIA_COLLECTION, ensure_collections
from qdrant_store.client import get_client
from qdrant_store.crud import get_point, search_vectors, scroll_points


st.set_page_config(page_title="Concolve - Misinformation Correlation", layout="wide")

ensure_collections()


@st.cache_resource
def _get_text_embedder():
    return get_text_embedder()


@st.cache_resource
def _get_image_embedder():
    return get_image_embedder()


def get_collection_counts() -> Dict[str, int]:
    client = get_client()
    return {
        CLAIMS_COLLECTION: client.count(collection_name=CLAIMS_COLLECTION).count,
        EVIDENCE_COLLECTION: client.count(collection_name=EVIDENCE_COLLECTION).count,
        MEDIA_COLLECTION: client.count(collection_name=MEDIA_COLLECTION).count,
    }


def show_corpus_status() -> None:
    try:
        counts = get_collection_counts()
    except Exception as exc:  # pragma: no cover - streamlit runtime visibility
        st.warning(f"Unable to read Qdrant collection counts: {exc}")
        return

    st.caption(
        "Corpus size - "
        f"claims: {counts[CLAIMS_COLLECTION]}, "
        f"evidence: {counts[EVIDENCE_COLLECTION]}, "
        f"memes: {counts[MEDIA_COLLECTION]}"
    )
    if all(count == 0 for count in counts.values()):
        st.warning("No data indexed yet. Use Ingest Corpus to add memes and text files.")
        return
    if counts[CLAIMS_COLLECTION] == 0:
        st.info("No claims indexed yet. Ingest text files or memes to generate claims.")
    if counts[EVIDENCE_COLLECTION] == 0:
        st.info("No evidence snippets indexed yet. Ingest text files to build evidence matches.")
    if counts[MEDIA_COLLECTION] == 0:
        st.info("No memes indexed yet. Ingest meme images to enable similarity search.")


def build_trace(points, path: str, collection: str) -> List[Dict[str, str]]:
    trace = []
    for point in points:
        payload_preview = {}
        if point.payload:
            payload_preview = {
                key: point.payload.get(key)
                for key in ["claim_text", "ocr_text", "snippet_text", "source_id"]
                if key in point.payload
            }
        trace.append(
            {
                "collection": collection,
                "point_id": str(point.id),
                "score": round(point.score, 4),
                "path": path,
                "filters": "",
                "payload_preview": str(payload_preview),
            }
        )
    return trace


def _init_verdict() -> Dict[str, float]:
    return {
        "support_count": 0,
        "contradict_count": 0,
        "mention_count": 0,
        "support_score": 0.0,
        "contradict_score": 0.0,
        "mention_score": 0.0,
    }


def _update_verdict(stats: Dict[str, float], stance: str, scores: Dict[str, float]) -> None:
    if stance == "support":
        stats["support_count"] += 1
    elif stance == "contradict":
        stats["contradict_count"] += 1
    else:
        stats["mention_count"] += 1
    stats["support_score"] += float(scores.get("support", 0.0))
    stats["contradict_score"] += float(scores.get("contradict", 0.0))
    stats["mention_score"] += float(scores.get("mention", 0.0))


def _finalize_verdict(stats: Dict[str, float]) -> Dict[str, float]:
    decisive = stats["support_count"] + stats["contradict_count"]
    support_strength = stats["support_score"]
    contradict_strength = stats["contradict_score"]
    if decisive < 2:
        label = "Inconclusive"
    elif support_strength >= contradict_strength * 1.25:
        label = "True (corpus-supported)"
    elif contradict_strength >= support_strength * 1.25:
        label = "False (corpus-contradicted)"
    else:
        label = "Mixed"
    stats["label"] = label
    return stats


def _push_evidence(
    ev,
    query_text: str,
    evidence: Dict[str, List[Dict[str, object]]],
    verdict: Dict[str, float],
    evidence_seen: set,
) -> None:
    ev_payload = ev.payload or {}
    evidence_id = str(ev_payload.get("evidence_id", ev.id))
    if evidence_id in evidence_seen:
        return
    evidence_seen.add(evidence_id)
    snippet_text = ev_payload.get("snippet_text", "")
    stance, scores = classify_stance_with_scores(snippet_text, query_text)
    _update_verdict(verdict, stance, scores)
    score = getattr(ev, "score", 0.0) or 0.0
    evidence[stance].append(
        {
            "evidence_id": evidence_id,
            "snippet_text": snippet_text,
            "source_id": ev_payload.get("source_id", ""),
            "score": score,
            "stance_score": round(scores.get(stance, 0.0), 4),
            "support_score": round(scores.get("support", 0.0), 4),
            "contradict_score": round(scores.get("contradict", 0.0), 4),
            "mention_score": round(scores.get("mention", 0.0), 4),
        }
    )


def _scan_evidence_for_query(
    query_text: str,
    evidence: Dict[str, List[Dict[str, object]]],
    verdict: Dict[str, float],
    evidence_seen: set,
    max_points: int = 400,
    require_match: bool = False,
) -> None:
    if not query_text.strip():
        return
    query_lower = query_text.lower()
    offset = None
    scanned = 0
    while scanned < max_points:
        points, next_offset = scroll_points(EVIDENCE_COLLECTION, limit=50, offset=offset)
        if not points:
            break
        for ev in points:
            scanned += 1
            if require_match:
                snippet = (ev.payload or {}).get("snippet_text", "")
                if query_lower not in snippet.lower():
                    continue
            _push_evidence(ev, query_text, evidence, verdict, evidence_seen)
            if len(evidence["support"]) >= 3 and len(evidence["contradict"]) >= 3:
                return
        if next_offset is None:
            break
        offset = next_offset


def retrieve_by_claim_text(query: str):
    text_embedder = _get_text_embedder()
    query_vector = text_embedder.embed([query])[0].tolist()
    claim_hits = search_vectors(CLAIMS_COLLECTION, "text_dense", query_vector, limit=5)
    evidence = {"support": [], "contradict": [], "mention": []}
    trace = build_trace(claim_hits, "text query", CLAIMS_COLLECTION)
    verdict = _init_verdict()
    evidence_seen = set()

    claim_rows = []
    similar_memes = []
    claim_ids = []
    for hit in claim_hits:
        payload = hit.payload or {}
        claim_id = payload.get("canonical_claim_id", hit.id)
        claim_ids.append(claim_id)
        claim_rows.append(
            {
                "claim_id": claim_id,
                "claim_text": payload.get("claim_text", ""),
                "score": hit.score,
                "last_seen_ts": payload.get("last_seen_ts", ""),
                "confidence": payload.get("confidence", 0.5),
            }
        )
        for media_id in payload.get("linked_media_ids", []):
            media_point = get_point(MEDIA_COLLECTION, media_id)
            if media_point:
                similar_memes.append(
                    {
                        "media_id": media_id,
                        "source_id": media_point.payload.get("source_id", ""),
                        "score": "linked",
                    }
                )
    for claim_id in claim_ids:
        filters = {"must": [{"key": "claim_id", "match": {"value": claim_id}}]}
        evidence_hits = search_vectors(
            EVIDENCE_COLLECTION,
            "snippet_dense",
            query_vector,
            limit=25,
            filters=filters,
        )
        trace.extend(build_trace(evidence_hits, "evidence expand", EVIDENCE_COLLECTION))
        for ev in evidence_hits:
            _push_evidence(ev, query, evidence, verdict, evidence_seen)

    global_hits = search_vectors(
        EVIDENCE_COLLECTION,
        "snippet_dense",
        query_vector,
        limit=50,
    )
    trace.extend(build_trace(global_hits, "evidence global", EVIDENCE_COLLECTION))
    for ev in global_hits:
        _push_evidence(ev, query, evidence, verdict, evidence_seen)

    if not evidence["support"] or not evidence["contradict"]:
        _scan_evidence_for_query(
            query,
            evidence,
            verdict,
            evidence_seen,
            max_points=400,
            require_match=True,
        )
    if not evidence["support"] or not evidence["contradict"]:
        _scan_evidence_for_query(
            query,
            evidence,
            verdict,
            evidence_seen,
            max_points=400,
            require_match=False,
        )

    for stance in evidence:
        evidence[stance].sort(
            key=lambda row: (row.get("stance_score", 0.0), row.get("score", 0.0)),
            reverse=True,
        )

    return claim_rows, evidence, similar_memes, trace, _finalize_verdict(verdict)


def retrieve_by_meme(image: Image.Image):
    text_embedder = _get_text_embedder()
    image_embedder = _get_image_embedder()
    ocr_text = clean_text(extract_text(image))
    ocr_vector = text_embedder.embed([ocr_text or "no text"])[0].tolist()
    image_vector = image_embedder.embed([image])[0].tolist()

    meme_hits = search_vectors(MEDIA_COLLECTION, "image_dense", image_vector, limit=6)
    claim_hits = search_vectors(CLAIMS_COLLECTION, "text_dense", ocr_vector, limit=5)

    trace = []
    trace.extend(build_trace(meme_hits, "image similarity", MEDIA_COLLECTION))
    trace.extend(build_trace(claim_hits, "ocr text", CLAIMS_COLLECTION))

    claim_rows = []
    candidate_claim_ids = set()
    for hit in claim_hits:
        payload = hit.payload or {}
        claim_id = payload.get("canonical_claim_id", hit.id)
        candidate_claim_ids.add(claim_id)
        claim_rows.append(
            {
                "claim_id": claim_id,
                "claim_text": payload.get("claim_text", ""),
                "score": hit.score,
                "last_seen_ts": payload.get("last_seen_ts", ""),
                "confidence": payload.get("confidence", 0.5),
            }
        )

    similar_memes = []
    for hit in meme_hits:
        payload = hit.payload or {}
        similar_memes.append(
            {
                "media_id": payload.get("media_id", hit.id),
                "source_id": payload.get("source_id", ""),
                "score": hit.score,
            }
        )
        for claim_id in payload.get("linked_claim_ids", []):
            candidate_claim_ids.add(claim_id)

    evidence = {"support": [], "contradict": [], "mention": []}
    verdict = _init_verdict()
    evidence_seen = set()
    for claim_id in candidate_claim_ids:
        filters = {
            "must": [
                {"key": "claim_id", "match": {"value": claim_id}},
            ]
        }
        evidence_hits = search_vectors(
            EVIDENCE_COLLECTION,
            "snippet_dense",
            ocr_vector,
            limit=25,
            filters=filters,
        )
        trace.extend(build_trace(evidence_hits, "evidence expand", EVIDENCE_COLLECTION))
        for ev in evidence_hits:
            _push_evidence(ev, ocr_text, evidence, verdict, evidence_seen)

    global_hits = search_vectors(
        EVIDENCE_COLLECTION,
        "snippet_dense",
        ocr_vector,
        limit=50,
    )
    trace.extend(build_trace(global_hits, "evidence global", EVIDENCE_COLLECTION))
    for ev in global_hits:
        _push_evidence(ev, ocr_text, evidence, verdict, evidence_seen)

    if not evidence["support"] or not evidence["contradict"]:
        _scan_evidence_for_query(
            ocr_text,
            evidence,
            verdict,
            evidence_seen,
            max_points=400,
            require_match=True,
        )
    if not evidence["support"] or not evidence["contradict"]:
        _scan_evidence_for_query(
            ocr_text,
            evidence,
            verdict,
            evidence_seen,
            max_points=400,
            require_match=False,
        )

    for stance in evidence:
        evidence[stance].sort(
            key=lambda row: (row.get("stance_score", 0.0), row.get("score", 0.0)),
            reverse=True,
        )

    return ocr_text, claim_rows, evidence, similar_memes, trace, _finalize_verdict(verdict)


st.title("Concolve: Multimodal Misinformation Correlation Engine")

page = st.sidebar.radio("Navigation", ["Analyze Meme", "Analyze Claim/Text", "Ingest Corpus"])

if page == "Analyze Meme":
    st.header("Analyze Meme")
    show_corpus_status()
    upload = st.file_uploader("Upload Meme Image", type=["png", "jpg", "jpeg"])
    if upload:
        image = Image.open(io.BytesIO(upload.read())).convert("RGB")
        st.image(image, caption="Uploaded Meme", use_container_width=True)
        ocr_text = clean_text(extract_text(image))
        st.subheader("OCR Text")
        st.code(ocr_text or "(No text detected)")
        st.subheader("Extracted Claim Candidates")
        st.write(extract_claims(ocr_text or ""))

        ocr_text, claim_rows, evidence, similar_memes, trace, verdict = retrieve_by_meme(image)
        st.subheader("Matched Canonical Claims")
        if claim_rows:
            st.dataframe(pd.DataFrame(claim_rows))
        else:
            st.info("No matching claims found. Ingest some data to populate the corpus.")

        st.subheader("Similar Meme Variants")
        if similar_memes:
            st.dataframe(pd.DataFrame(similar_memes))
        else:
            st.info("No similar meme variants found.")

        st.subheader("Verdict")
        st.markdown(f"**{verdict['label']}**")
        st.caption(
            "Evidence counts - "
            f"support: {verdict['support_count']}, "
            f"contradict: {verdict['contradict_count']}, "
            f"mention: {verdict['mention_count']}"
        )

        st.subheader("Evidence Snippets")
        for stance, rows in evidence.items():
            st.markdown(f"**{stance.title()}**")
            if rows:
                st.dataframe(pd.DataFrame(rows))
            else:
                st.info(f"No {stance} evidence found.")

        st.subheader("Timeline")
        timeline = [
            {
                "claim_id": row["claim_id"],
                "last_seen_ts": row["last_seen_ts"],
            }
            for row in claim_rows
        ]
        st.dataframe(pd.DataFrame(timeline))

        with st.expander("Why this result?"):
            st.dataframe(pd.DataFrame(trace))

elif page == "Analyze Claim/Text":
    st.header("Analyze Claim/Text")
    show_corpus_status()
    query = st.text_area("Enter a claim or text")
    if query:
        claim_rows, evidence, similar_memes, trace, verdict = retrieve_by_claim_text(query)
        st.subheader("Matched Canonical Claims")
        if claim_rows:
            st.dataframe(pd.DataFrame(claim_rows))
        else:
            st.info("No matching claims found. Ingest some data to populate the corpus.")

        st.subheader("Verdict")
        st.markdown(f"**{verdict['label']}**")
        st.caption(
            "Evidence counts - "
            f"support: {verdict['support_count']}, "
            f"contradict: {verdict['contradict_count']}, "
            f"mention: {verdict['mention_count']}"
        )

        st.subheader("Evidence Snippets")
        for stance, rows in evidence.items():
            st.markdown(f"**{stance.title()}**")
            if rows:
                st.dataframe(pd.DataFrame(rows))
            else:
                st.info(f"No {stance} evidence found.")

        st.subheader("Linked Meme Variants")
        if similar_memes:
            st.dataframe(pd.DataFrame(similar_memes))
        else:
            st.info("No linked meme variants found.")

        with st.expander("Why this result?"):
            st.dataframe(pd.DataFrame(trace))

elif page == "Ingest Corpus":
    st.header("Ingest Corpus")
    memes = st.file_uploader("Upload Memes", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    texts = st.file_uploader("Upload Text Files", type=["txt"], accept_multiple_files=True)
    if st.button("Ingest"):
        summary = {
            "memes_ingested": 0,
            "memes_deduped": 0,
            "evidence_added": 0,
            "claims_created": 0,
        }
        for meme in memes or []:
            path = f"/tmp/{meme.name}"
            with open(path, "wb") as f:
                f.write(meme.read())
            result = ingest_meme(path)
            summary["memes_ingested"] += result["memes_ingested"]
            summary["memes_deduped"] += result["memes_deduped"]

        for text_file in texts or []:
            path = f"/tmp/{text_file.name}"
            with open(path, "wb") as f:
                f.write(text_file.read())
            result = ingest_text(path)
            summary["evidence_added"] += result["evidence_added"]
            summary["claims_created"] += result["claims_created"]

        st.success("Ingestion completed")
        st.json(summary)

    if st.button("Run decay"):
        updated = apply_decay()
        st.info(f"Decay applied to {updated} claims")
