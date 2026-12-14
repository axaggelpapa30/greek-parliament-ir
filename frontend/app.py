import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Greek Parliament IR System (1989–2020)",
    page_icon="🏛️",
    layout="wide",
)


@st.cache_data(ttl=3600, show_spinner=False)
def api_get(endpoint: str, params: dict | None = None):
    """Καλεί το FastAPI backend (GET) με caching για στιγμιαία εναλλαγή καρτελών."""
    resp = requests.get(f"{API_BASE}{endpoint}", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def api_post(endpoint: str, payload: dict):
    """Καλεί το FastAPI backend (POST) για live υπολογισμούς."""
    resp = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=30)
    if resp.status_code >= 400:
        detail = resp.json().get("detail", "Σφάλμα αιτήματος.")
        raise ValueError(detail)
    return resp.json()


def render_header(overview: dict) -> None:
    st.title("🏛️ Σύστημα Ανάκτησης Πληροφορίας — Ελληνικό Κοινοβούλιο (1989–2020)")
    st.caption("Okapi BM25 Search • KL-Divergence Keywords • MP Cosine Similarity • LSI (SVD) • Spherical K-Means • Party Classifier")

    stats = overview["stats"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Σύνολο Ομιλιών", f"{stats['n_docs']:,}")
    c2.metric("Μη-Κενές Ομιλίες", f"{stats['n_non_empty']:,}")
    c3.metric("Μέγεθος Λεξιλογίου", f"{stats['vocab_size']:,} stems")
    c4.metric("Postings Ευρετηρίου", f"{stats['nnz_postings']:,}")
    st.divider()


def render_search_tab(overview: dict) -> None:
    st.subheader("🔍 Μηχανή Αναζήτησης Ομιλιών (Okapi BM25)")
    filters = overview["filters"]

    with st.form("search_form"):
        col_q, col_k = st.columns([4, 1])
        query = col_q.text_input(
            "Ερώτημα αναζήτησης",
            value="μνημόνιο δντ τρόικα",
            placeholder="π.χ. ολυμπιακοί αγώνες, παιδεία πανεπιστήμια, πανδημία...",
        )
        top_k = col_k.number_input("Top-K αποτελέσματα", min_value=5, max_value=50, value=10, step=5)

        f1, f2, f3, f4 = st.columns([2, 2, 2, 1.5])
        year_range = f1.slider(
            "Χρονικό διάστημα",
            min_value=filters["year_min"],
            max_value=filters["year_max"],
            value=(filters["year_min"], filters["year_max"]),
        )
        party = f2.selectbox("Κόμμα (προαιρετικό)", ["(Όλα τα κόμματα)"] + filters["parties"])
        member = f3.selectbox("Βουλευτής (προαιρετικό)", ["(Όλοι οι βουλευτές)"] + filters["members"])
        min_words = f4.number_input("Ελάχιστες λέξεις", min_value=0, max_value=1000, value=20, step=10)

        submitted = st.form_submit_button("Αναζήτηση", type="primary", use_container_width=True)

    if submitted or "last_search" not in st.session_state:
        params = {
            "q": query,
            "top_k": int(top_k),
            "year_from": int(year_range[0]),
            "year_to": int(year_range[1]),
            "min_words": int(min_words),
        }
        if party != "(Όλα τα κόμματα)":
            params["party"] = party
        if member != "(Όλοι οι βουλευτές)":
            params["member"] = member

        st.session_state["last_search"] = api_get("/api/search", params=params)

    res = st.session_state["last_search"]
    st.info(
        f"Βρέθηκαν **{res['total_hits']:,}** σχετικές ομιλίες σε **{res['latency_ms']} ms** "
        f"| Stems ερωτήματος: `{', '.join(res['query_stems'])}`"
    )

    if not res["results"]:
        st.warning("Δεν βρέθηκαν αποτελέσματα με τα επιλεγμένα φίλτρα.")
        return

    for item in res["results"]:
        with st.container(border=True):
            st.markdown(
                f"**#{item['rank']}** • `{item['sitting_date']}` • **{item['member_name'] or 'Άγνωστος'}** "
                f"(*{item['political_party'] or 'Χωρίς κόμμα'}*) — "
                f"`BM25: {item['score']}` | `{item['word_count']} λέξεις` | Θεματική: *{item['cluster_label']}*"
            )
            st.markdown(item["snippet"])

    st.markdown("### 📄 Προβολή Πλήρους Ομιλίας & Keywords Ομιλίας (Ζητούμενο 2)")
    options = {
        f"#{r['rank']} — {r['sitting_date']} | {r['member_name'] or 'Άγνωστος'} (ID: {r['speech_id']})": r["speech_id"]
        for r in res["results"]
    }
    selected_label = st.selectbox("Επίλεξε ομιλία από τα παραπάνω αποτελέσματα:", list(options.keys()))
    if selected_label:
        detail = api_get(f"/api/speech/{options[selected_label]}", params={"top_keywords": 10})
        col_txt, col_kw = st.columns([2.2, 1])
        with col_txt:
            st.markdown(
                f"**Ημερομηνία:** {detail['sitting_date']} | **Περιφέρεια:** {detail['member_region'] or '-'} | "
                f"**Θέμα:** {detail['cluster_label']}"
            )
            st.text_area("Πλήρες κείμενο πρακτικών", detail["speech"], height=260)
        with col_kw:
            st.markdown("**Top-10 Keywords Ομιλίας (Sublinear TF-IDF)**")
            if detail["keywords"]:
                df_kw = pd.DataFrame(detail["keywords"])
                fig = px.bar(
                    df_kw.iloc[::-1], x="score", y="word", orientation="h",
                    labels={"score": "TF-IDF", "word": ""}, height=280,
                )
                fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, use_container_width=True)


def render_keywords_tab(overview: dict) -> None:
    st.subheader("📈 Λέξεις-Κλειδιά & Χρονική Εξέλιξη (KL-Divergence Keyness)")
    mode = st.radio(
        "Επίπεδο Ανάλυσης:",
        ["Όλη η Βουλή ανά Έτος (1989–2020)", "Ανά Κόμμα & Εξέλιξη στον Χρόνο", "Ανά Βουλευτή & Εξέλιξη στον Χρόνο"],
        horizontal=True,
    )

    if mode == "Όλη η Βουλή ανά Έτος (1989–2020)":
        yearly = api_get("/api/keywords/years")
        years_sorted = sorted(yearly.keys())
        sel_year = st.select_slider("Επίλεξε Έτος:", options=years_sorted, value="2015" if "2015" in years_sorted else years_sorted[-1])

        df_y = pd.DataFrame(yearly[sel_year])
        c1, c2 = st.columns([1.4, 1])
        with c1:
            fig = px.bar(
                df_y.iloc[::-1], x="score", y="word", orientation="h",
                text="lift", title=f"Top-15 Διακριτικές Λέξεις-Κλειδιά — Έτος {sel_year}",
                labels={"score": "KL-Keyness Score", "word": ""},
            )
            fig.update_traces(texttemplate="%{text}x", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown(f"**Αναλυτικός Πίνακας ({sel_year})**")
            st.dataframe(df_y[["word", "tf", "lift", "score"]], use_container_width=True, hide_index=True)

        # Σύνοψη κορυφαίων λέξεων όλων των ετών
        timeline_rows = [
            {"Έτος": yr, "Top-6 Λέξεις-Κλειδιά": ", ".join(f"{x['word']} ({x['lift']}x)" for x in yearly[yr][:6])}
            for yr in years_sorted
        ]
        with st.expander("📅 Χρονολόγιο Κορυφαίων Θεμάτων Βουλής (1989–2020)", expanded=True):
            st.dataframe(pd.DataFrame(timeline_rows), use_container_width=True, hide_index=True)

    elif mode == "Ανά Κόμμα & Εξέλιξη στον Χρόνο":
        parties = overview["keyword_parties"]
        default_idx = parties.index("νεα δημοκρατια") if "νεα δημοκρατια" in parties else 0
        sel_party = st.selectbox("Επίλεξε Κόμμα:", parties, index=default_idx)
        pdata = api_get("/api/keywords/party", params={"party": sel_party})

        c1, c2 = st.columns(2)
        with c1:
            df_ov = pd.DataFrame(pdata["overall"])
            fig1 = px.bar(
                df_ov.iloc[::-1], x="score", y="word", orientation="h",
                title=f"Συνολικά Keywords: {sel_party}", labels={"score": "KL-Keyness", "word": ""},
            )
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            avail_years = sorted(pdata["by_year"].keys())
            if avail_years:
                yr = st.select_slider("Έτος για το επιλεγμένο κόμμα:", options=avail_years, value=avail_years[-1])
                df_py = pd.DataFrame(pdata["by_year"][yr])
                fig2 = px.bar(
                    df_py.iloc[::-1], x="score", y="word", orientation="h",
                    title=f"{sel_party} — Έτος {yr}", labels={"score": "KL-Keyness", "word": ""},
                )
                st.plotly_chart(fig2, use_container_width=True)

    else:
        members = overview["keyword_members"]
        sel_member = st.selectbox("Επίλεξε Βουλευτή:", members, index=0)
        mdata = api_get("/api/keywords/member", params={"member": sel_member})

        c1, c2 = st.columns(2)
        with c1:
            df_ov = pd.DataFrame(mdata["overall"])
            fig1 = px.bar(
                df_ov.iloc[::-1], x="score", y="word", orientation="h",
                title=f"Συνολικά Keywords: {sel_member}", labels={"score": "KL-Keyness", "word": ""},
            )
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            avail_years = sorted(mdata["by_year"].keys())
            if avail_years:
                yr = st.select_slider("Έτος θητείας:", options=avail_years, value=avail_years[-1])
                df_my = pd.DataFrame(mdata["by_year"][yr])
                fig2 = px.bar(
                    df_my.iloc[::-1], x="score", y="word", orientation="h",
                    title=f"{sel_member} — Έτος {yr}", labels={"score": "KL-Keyness", "word": ""},
                )
                st.plotly_chart(fig2, use_container_width=True)


def render_similarity_tab(overview: dict) -> None:
    st.subheader("🤝 Ομοιότητα Μελών του Κοινοβουλίου (Cosine Similarity)")

    c1, c2 = st.columns([1, 2])
    k_val = c1.slider("Παράμετρος Top-k ζευγών:", min_value=5, max_value=50, value=15, step=5)
    mode_label = c2.radio(
        "Φίλτρο ζευγών:",
        ["Όλα τα ζεύγη", "Μόνο Διακομματικά (Διαφορετικό Κόμμα)", "Μόνο Ενδοκομματικά (Ίδιο Κόμμα)"],
        horizontal=True,
    )
    mode_map = {
        "Όλα τα ζεύγη": "all",
        "Μόνο Διακομματικά (Διαφορετικό Κόμμα)": "cross_party",
        "Μόνο Ενδοκομματικά (Ίδιο Κόμμα)": "same_party",
    }

    data = api_get("/api/mp-similarity/top-k", params={"k": int(k_val), "mode": mode_map[mode_label]})
    df_pairs = pd.DataFrame(data["pairs"])
    df_pairs["shared_terms_str"] = df_pairs["shared_terms"].apply(lambda x: ", ".join(x))

    st.dataframe(
        df_pairs[["rank", "similarity", "mp_a", "party_a", "mp_b", "party_b", "shared_terms_str"]].rename(
            columns={
                "rank": "#",
                "similarity": "Cosine Sim",
                "mp_a": "Βουλευτής Α",
                "party_a": "Κόμμα Α",
                "mp_b": "Βουλευτής Β",
                "party_b": "Κόμμα Β",
                "shared_terms_str": "Κοινοί Χαρακτηριστικοί Όροι",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("### 🔎 Βρες τους Πιο Όμοιους Βουλευτές για έναν Συγκεκριμένο Βουλευτή")
    col_m, col_mk = st.columns([3, 1])
    sel_mp = col_m.selectbox("Επίλεξε Βουλευτή:", overview["similarity_members"])
    mp_k = col_mk.number_input("Top-k γείτονες:", min_value=3, max_value=25, value=8)

    mp_res = api_get("/api/mp-similarity/member", params={"member": sel_mp, "k": int(mp_k)})
    info = mp_res["member"]
    st.caption(
        f"Κύριο κόμμα: **{info['primary_party']}** | Ομιλίες: **{info['speech_count']:,}** | "
        f"Περίοδος: **{info['year_min']}–{info['year_max']}**"
    )
    df_nb = pd.DataFrame(mp_res["neighbors"])
    df_nb["shared_terms"] = df_nb["shared_terms"].apply(lambda x: ", ".join(x))
    st.dataframe(df_nb, use_container_width=True, hide_index=True)


def render_lsi_tab() -> None:
    st.subheader("🧠 Θεματική Μοντελοποίηση LSI (Truncated SVD — 50 Διαστάσεις)")
    lsi_data = api_get("/api/lsi/topics")
    topics = lsi_data["topics"]

    df_scree = pd.DataFrame([
        {"Topic": f"T{t['topic_id']}", "Singular Value (σ)": t["singular_value"], "Variance (%)": t["explained_variance_pct"]}
        for t in topics
    ])
    fig_scree = px.line(
        df_scree, x="Topic", y="Singular Value (σ)", markers=True,
        title="Scree Plot: Φάσμα Ιδιαζουσών Τιμών (Singular Values) των 50 Διαστάσεων LSI",
    )
    st.plotly_chart(fig_scree, use_container_width=True)

    topic_options = {
        f"Topic {t['topic_id']} (σ={t['singular_value']}): {', '.join(x['word'] for x in t['positive_terms'][:5])}": t["topic_id"]
        for t in topics
    }
    sel_label = st.selectbox("Εξερεύνηση Λανθάνουσας Θεματικής Διάστασης:", list(topic_options.keys()))
    t_obj = topics[topic_options[sel_label]]

    c1, c2 = st.columns(2)
    with c1:
        df_pos = pd.DataFrame(t_obj["positive_terms"])
        fig_pos = px.bar(
            df_pos.iloc[::-1], x="weight", y="word", orientation="h",
            title="Θετικός Πόλος [+] — Κορυφαίοι Όροι", labels={"weight": "SVD Weight", "word": ""},
        )
        st.plotly_chart(fig_pos, use_container_width=True)
    with c2:
        if t_obj["negative_terms"]:
            df_neg = pd.DataFrame(t_obj["negative_terms"])
            fig_neg = px.bar(
                df_neg, x="weight", y="word", orientation="h",
                title="Αρνητικός Πόλος [-] — Αντιπαραβαλλόμενοι Όροι", labels={"weight": "SVD Weight", "word": ""},
                color_discrete_sequence=["#ef553b"],
            )
            st.plotly_chart(fig_neg, use_container_width=True)
        else:
            st.info("Αυτή η διάσταση είναι μονοπολική (δεν έχει ισχυρούς αρνητικούς όρους).")

    st.markdown("**Αντιπροσωπευτικές Ομιλίες αυτής της Θεματικής Διάστασης:**")
    st.dataframe(pd.DataFrame(t_obj["sample_speeches"]), use_container_width=True, hide_index=True)


def render_clustering_tab() -> None:
    st.subheader("🗂️ Ομαδοποίηση Ομιλιών (Spherical MiniBatch K-Means στον χώρο LSI)")
    summary_data = api_get("/api/clustering/summary")
    clusters = summary_data["clusters"]
    eval_rows = summary_data["evaluation"]

    c1, c2 = st.columns(2)
    with c1:
        df_c = pd.DataFrame([
            {
                "Cluster": f"C{c['cluster_id']}: {c['auto_label'][:28]}",
                "Ομιλίες": c["size_all_speeches"],
                "Intra-Cosine": c["intra_cosine_similarity"],
                "Gain": f"{c['cohesion_gain']}x",
            }
            for c in clusters
        ])
        fig_size = px.bar(
            df_c.iloc[::-1], x="Ομιλίες", y="Cluster", orientation="h", text="Gain",
            title="Μέγεθος & Συντελεστής Συνοχής (vs Baseline) ανά Cluster",
        )
        fig_size.update_traces(textposition="outside")
        st.plotly_chart(fig_size, use_container_width=True)

    with c2:
        if eval_rows:
            df_ev = pd.DataFrame(eval_rows)
            fig_ev = go.Figure()
            fig_ev.add_trace(go.Scatter(x=df_ev["k"], y=df_ev["silhouette_cosine"], mode="lines+markers", name="Cosine Silhouette"))
            fig_ev.add_trace(go.Scatter(x=df_ev["k"], y=df_ev["mean_intra_cosine"], mode="lines+markers", name="Intra-Cluster Cosine"))
            fig_ev.update_layout(title="Επιλογή K: Cosine Silhouette & Ενδο-ομαδική Ομοιότητα", xaxis_title="Αριθμός Ομάδων (K)")
            st.plotly_chart(fig_ev, use_container_width=True)

    st.markdown("### 🗺️ 2D Σημασιολογικός Χάρτης Ομιλιών (PCA προβολή)")
    map_rows = api_get("/api/clustering/map", params={"limit": 3000})
    df_map = pd.DataFrame(map_rows)
    fig_map = px.scatter(
        df_map, x="x", y="y", color="cluster_label",
        hover_data=["member_name", "political_party", "year", "speech_id"],
        opacity=0.65, height=520,
    )
    fig_map.update_traces(marker=dict(size=5))
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("### 🔬 Εξερεύνηση Μεμονωμένου Cluster")
    c_opts = {f"Cluster {c['cluster_id']} — {c['auto_label']} ({c['size_all_speeches']:,} ομιλίες)": c["cluster_id"] for c in clusters}
    sel_c = st.selectbox("Επίλεξε Cluster:", list(c_opts.keys()))
    c_obj = clusters[c_opts[sel_c]]
    col_k, col_p = st.columns(2)
    col_k.dataframe(pd.DataFrame(c_obj["top_keywords"]), use_container_width=True, hide_index=True)
    col_p.markdown(f"**Κορυφαίο Έτος:** `{c_obj['peak_year']}` | **Ενδο-ομαδική Ομοιότητα:** `{c_obj['intra_cosine_similarity']}` (`{c_obj['cohesion_gain']}x`)")
    col_p.json(c_obj["top_parties"])


def render_classifier_tab() -> None:
    st.subheader("🎯 Ζητούμενο 6: Αυτόματη Αναγνώριση Κόμματος από το Κείμενο Ομιλίας")
    metrics = api_get("/api/classifier/metrics")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy (6 Κόμματα)", f"{metrics['accuracy'] * 100:.2f}%", delta="vs 16.7% τυχαίο")
    m2.metric("Macro-F1 Score", f"{metrics['macro_f1'] * 100:.2f}%")
    m3.metric("Ομιλίες Εκπαίδευσης", f"{metrics['n_train']:,}")
    m4.metric("Αθέατο Test Set", f"{metrics['n_test']:,}")

    st.markdown("### 🔮 Live Δοκιμή: «Μάντεψε το Κόμμα»")
    presets = {
        "Κείμενο 1 (Κοινωνικό / Εργατικό)": "Η εργατική τάξη και τα λαϊκά στρώματα αντιστέκονται στα μονοπώλια και την αντιλαϊκή πολιτική της Ευρωπαϊκής Ένωσης.",
        "Κείμενο 2 (Φιλελεύθερο / Μεταρρυθμιστικό)": "Πρέπει να μειώσουμε τους φόρους στις επιχειρήσεις, να προσελκύσουμε ιδιωτικές επενδύσεις και να επιταχύνουμε τις μεταρρυθμίσεις.",
        "Κείμενο 3 (Κοινωνικό Κράτος / Κρίση)": "Η κοινωνική συνοχή, το κοινωνικό κράτος και η στήριξη των ευάλωτων πολιτών απέναντι στην ανθρωπιστική κρίση είναι προτεραιότητά μας.",
    }
    p_cols = st.columns(3)
    for idx, (label, text_val) in enumerate(presets.items()):
        if p_cols[idx].button(label, use_container_width=True):
            st.session_state["clf_input"] = text_val

    user_text = st.text_area(
        "Γράψε ή επικόλλησε ένα απόσπασμα πολιτικού λόγου στα Ελληνικά:",
        value=st.session_state.get("clf_input", list(presets.values())[0]),
        height=120,
    )
    if st.button("Πρόβλεψη Κόμματος", type="primary"):
        try:
            pred_res = api_post("/api/classifier/predict", {"text": user_text})
            df_pred = pd.DataFrame(pred_res["predictions"])
            fig_pred = px.bar(
                df_pred.iloc[::-1], x="probability", y="party", orientation="h",
                text="probability", title="Κατανομή Πιθανοτήτων ανά Κόμμα (%)",
                labels={"probability": "Πιθανότητα (%)", "party": ""},
            )
            fig_pred.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(fig_pred, use_container_width=True)
        except ValueError as err:
            st.warning(str(err))

    st.divider()
    c_cm, c_sig = st.columns([1.2, 1])
    with c_cm:
        st.markdown("**Confusion Matrix (20% Αθέατο Test Set)**")
        classes = metrics["classes"]
        cm = metrics["confusion_matrix"]
        fig_cm = px.imshow(
            cm, x=classes, y=classes, text_auto=True, color_continuous_scale="Blues",
            labels=dict(x="Πρόβλεψη Μοντέλου", y="Πραγματικό Κόμμα", color="Ομιλίες"),
        )
        st.plotly_chart(fig_cm, use_container_width=True)
    with c_sig:
        st.markdown("**Λέξεις-Υπογραφή ανά Κόμμα (Top Βάρη)**")
        sel_p = st.selectbox("Κόμμα:", classes)
        df_sig = pd.DataFrame(metrics["signature_words"][sel_p])
        st.dataframe(df_sig, use_container_width=True, hide_index=True)


def main() -> None:
    try:
        overview = api_get("/api/overview")
    except requests.RequestException:
        st.error(
            "⚠️ Δεν βρέθηκε ενεργός FastAPI server στο http://127.0.0.1:8000.\n\n"
            "Άνοιξε ένα δεύτερο τερματικό στο VS Code και τρέξε:\n"
            "`uvicorn backend.main:app --port 8000`"
        )
        st.stop()

    render_header(overview)

    tabs = st.tabs([
        "🔍 1. Αναζήτηση BM25",
        "📈 2. Λέξεις-Κλειδιά & Χρόνος",
        "🤝 3. Ομοιότητα Βουλευτών",
        "🧠 4. Θεματικές Περιοχές LSI",
        "🗂️ 5. Ομαδοποίηση (Clustering)",
        "🎯 6. Πρόβλεψη Κόμματος (ML)",
    ])
    with tabs[0]:
        render_search_tab(overview)
    with tabs[1]:
        render_keywords_tab(overview)
    with tabs[2]:
        render_similarity_tab(overview)
    with tabs[3]:
        render_lsi_tab()
    with tabs[4]:
        render_clustering_tab()
    with tabs[5]:
        render_classifier_tab()


if __name__ == "__main__":
    main()
