"""The application of the project: fire-weather indicators, the ignition risk, the types of
fire weather, and the monitoring.

Run locally:   streamlit run app/streamlit_app.py
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# A copy of the repository may have the packages installed but not this project itself.
# Adding src/ to the search path makes the imports below work in both cases.
sys.path.insert(0, str(ROOT / "src"))

from wildfire_pipeline import features, kpis, transform  # noqa: E402
from wildfire_pipeline.monitoring import MAX_AGE_HOURS, completeness, freshness  # noqa: E402

FIRE, ASH = "#C8553D", "#56666E"  # the two colours of the charts
TABLE = ROOT / "data" / "processed" / "sites_daily.parquet"
MODELS = ROOT / "models"
MONITORING = ROOT / "reports" / "monitoring.json"

# Exercise C: the names given in TP4 to the clusters of the registered model (k-means, k = 3),
# from their profiles (reports/clusters_registered.png).
CLUSTER_NAMES = {
    0: "Sec modéré",
    1: "Humide",
    2: "Chaud et très sec",
}
CLUSTER_COLOURS = {"Sec modéré": "#E0A458", "Humide": "#4A7FA5", "Chaud et très sec": FIRE}

st.set_page_config(
    page_title="Risque d'incendie", page_icon=":material/local_fire_department:", layout="wide"
)


def cluster_name(label: int) -> str:
    return CLUSTER_NAMES.get(int(label), f"Type {label}")


@st.cache_data(ttl=3600)  # read the file again at most once an hour
def load_daily() -> pd.DataFrame:
    return pd.read_parquet(TABLE)


@st.cache_data(ttl=3600)
def load_site_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Features of every site and day with 30 days of history (the model's inputs)."""
    return transform.site_features(daily).dropna().reset_index(drop=True)


@st.cache_resource
def load_model(name: str):
    """Return (model, card), or (None, None) when the model has not been exported yet."""
    model_path, card_path = MODELS / f"{name}.joblib", MODELS / f"{name}.json"
    if not model_path.exists():
        return None, None
    return joblib.load(model_path), json.loads(card_path.read_text(encoding="utf-8"))


@st.cache_data
def load_training_reference() -> pd.DataFrame:
    return pd.read_parquet(MODELS / "training_reference.parquet")


def no_model_warning() -> None:
    st.warning(
        "Pas encore de modèle. Lancer `python -m wildfire_pipeline.export_models` "
        "puis committer models/."
    )


daily = load_daily()
site_days = load_site_features(daily)

st.title("Risque d'ignition des feux de forêt aux États-Unis")
st.caption(
    "Météo quotidienne gridMET (University of Idaho) de 8 sites, mise à jour chaque matin. "
    "Modèle entraîné sur le jeu Kaggle FireCastRL (gridMET + départs de feu IRWIN, 2014-2025). "
    "Projet de cours, M2 SID, Aix-Marseille Université : pas un outil opérationnel."
)

fresh = freshness(daily, now=datetime.now(UTC))
message = (
    f"Météo disponible jusqu'au {fresh['last_date']} "
    f"(fin de journée il y a {fresh['age_hours']:.0f} h ; "
    "gridMET publie avec 1 à 2 jours de retard)."
)
if fresh["ok"]:
    st.success(message, icon=":material/check_circle:")
else:
    st.error(
        f"{message} Plus de {MAX_AGE_HOURS} heures : le rafraîchissement quotidien est "
        "peut-être cassé.",
        icon=":material/error:",
    )

tab_kpis, tab_risk, tab_clusters, tab_monitoring = st.tabs(
    ["Indicateurs", "Risque d'ignition", "Types de temps", "Monitoring"]
)

# ------------------------------------------------------------------------------- Indicators
with tab_kpis:
    summary = kpis.fire_weather_summary(daily)
    spells = kpis.longest_dry_spell(daily)
    driest = summary.sort_values("days_since_rain", ascending=False).iloc[0]
    hottest = summary.sort_values("erc", ascending=False).iloc[0]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sites surveillés", f"{daily['site'].nunique()}", border=True)
    col2.metric(
        f"Sans pluie depuis le plus longtemps : {driest['site']}",
        f"{driest['days_since_rain']} jours",
        border=True,
    )
    col3.metric(f"ERC le plus élevé : {hottest['site']}", f"{hottest['erc']:.0f}", border=True)
    # Exercise A of TP5: the KPI of TP4, with its definition just below.
    col4.metric(f"Plus longue sécheresse : {spells.idxmax()}", f"{spells.max()} jours", border=True)
    st.caption(
        "Jour sec : moins de 1 mm de pluie. « Sans pluie depuis » : jours secs consécutifs "
        "jusqu'au dernier jour disponible. « Plus longue sécheresse » : plus grand nombre de "
        f"jours secs consécutifs depuis le {daily['date'].min():%d/%m/%Y} ; un jour manquant "
        "interrompt la série. ERC (Energy Release Component) : énergie que libérerait le "
        "combustible en brûlant, indice sans unité du système américain NFDRS (0 = humide, "
        "au-delà de 60 = très sec)."
    )

    st.subheader("Dernier jour disponible, par site")
    st.dataframe(
        summary.rename(
            columns={
                "site": "Site",
                "date": "Jour",
                "tmmx": "T max (°C)",
                "rmin": "Humidité min (%)",
                "vs": "Vent (m/s)",
                "vpd": "Déficit de vapeur (kPa)",
                "fm100": "Humidité bois 100 h (%)",
                "erc": "ERC",
                "rain_30d_mm": "Pluie 30 j (mm)",
                "days_since_rain": "Jours sans pluie",
            }
        ),
        hide_index=True,
        column_config={"Jour": st.column_config.DateColumn(format="DD/MM/YYYY")},
    )

    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.subheader("ERC quotidien par site")
        st.line_chart(
            daily.pivot(index="date", columns="site", values="erc"),
            x_label="Jour",
            y_label="ERC (sans unité)",
            height=360,
        )
    with right.container(border=True):
        st.subheader("Part des séquences avec départ de feu, par mois")
        if (MODELS / "training_reference.parquet").exists():
            rate = kpis.ignition_rate_by_month(load_training_reference())
            st.bar_chart(rate, x_label="Mois", y_label="Part des séquences", color=FIRE, height=300)
            st.caption(
                "Échantillon d'entraînement (2014-2021). Attention : c'est une propriété de "
                "l'échantillon Kaggle, dont les auteurs ont tiré eux-mêmes les jours sans feu, "
                "pas la probabilité réelle qu'un feu démarre un jour donné."
            )

# ---------------------------------------------------------------------------- Ignition risk
with tab_risk:
    classifier, card = load_model("ignition-classifier")
    if classifier is None:
        no_model_warning()
    else:
        params = card["params"]
        st.write(
            f"Modèle **{params['model']}**, version {card['version']}, entraîné sur les "
            f"séquences du {params['train_from']} au {params['train_to']}, testé du "
            f"{params['test_from']} au {params['test_to']} : ROC-AUC "
            f"{card['metrics']['roc_auc']:.2f} (0,5 = hasard), PR-AUC "
            f"{card['metrics']['pr_auc']:.2f} (hasard : {float(params['test_ignition_rate']):.2f})."
        )
        # Exercise B of TP5: a decision, with a threshold chosen by the user.
        threshold = st.slider("Seuil de décision (probabilité)", 0.05, 0.95, 0.5, 0.05)
        st.caption(
            "Baisser le seuil déclenche plus d'alertes et manque moins de départs de feu "
            "(rappel plus élevé, plus de fausses alertes) ; l'augmenter donne des alertes plus "
            "sûres mais en manque davantage (précision plus élevée, rappel plus faible)."
        )

        latest = site_days.sort_values("date").groupby("site").tail(1).sort_values("site")
        latest = latest.assign(
            probability=classifier.predict_proba(latest[features.CLASSIFIER_FEATURES])[:, 1]
        )
        latest["alerte"] = latest["probability"] >= threshold
        st.subheader("Aujourd'hui, par site (dernier jour disponible)")
        st.dataframe(
            latest[["site", "date", "probability", "alerte", "erc", "dry_days_30d"]],
            hide_index=True,
            column_config={
                "site": st.column_config.TextColumn("Site"),
                "date": st.column_config.DateColumn("Jour", format="DD/MM/YYYY"),
                "probability": st.column_config.ProgressColumn(
                    "Probabilité", format="%.2f", min_value=0, max_value=1
                ),
                "alerte": st.column_config.CheckboxColumn("Alerte"),
                "erc": st.column_config.NumberColumn("ERC", format="%.0f"),
                "dry_days_30d": st.column_config.NumberColumn("Jours secs sur 30"),
            },
        )

        st.subheader("Un site, un jour")
        left, right = st.columns(2)
        site = left.selectbox("Site", sorted(site_days["site"].unique()))
        dates = site_days.loc[site_days["site"] == site, "date"]
        day = left.selectbox(
            "Jour", list(dates.sort_values(ascending=False)), format_func=lambda d: f"{d:%d/%m/%Y}"
        )
        row = site_days[(site_days["site"] == site) & (site_days["date"] == day)]
        x = row[features.CLASSIFIER_FEATURES].copy()
        right.write("Et si... (modifier la météo de ce jour)")
        x["tmmx"] = right.number_input("T max du jour (°C)", value=float(x["tmmx"].iloc[0]))
        x["rmin"] = right.number_input(
            "Humidité min du jour (%)",
            value=float(x["rmin"].iloc[0]),
            min_value=0.0,
            max_value=100.0,
        )
        x["vs"] = right.number_input(
            "Vent moyen du jour (m/s)", value=float(x["vs"].iloc[0]), min_value=0.0
        )
        probability = float(classifier.predict_proba(x)[0, 1])
        with st.container(border=True):
            st.metric("Probabilité d'un départ de feu", f"{probability:.0%}")
            st.progress(probability)
            if probability >= threshold:
                st.error(
                    f"{site}, {day:%d/%m/%Y} : conditions d'ignition "
                    f"({probability:.0%} ≥ {threshold:.0%}).",
                    icon=":material/warning:",
                )
            else:
                st.success(
                    f"{site}, {day:%d/%m/%Y} : pas d'alerte ({probability:.0%} < {threshold:.0%})."
                )

        st.subheader("Plusieurs situations à la fois")
        st.write("Téléverser un CSV avec ces colonnes : " + ", ".join(features.CLASSIFIER_FEATURES))
        uploaded = st.file_uploader("Fichier CSV", type="csv")
        if uploaded is not None:
            batch = pd.read_csv(uploaded)
            missing = [c for c in features.CLASSIFIER_FEATURES if c not in batch.columns]
            if missing:
                st.error(f"Colonnes manquantes : {', '.join(missing)}")
            else:
                batch["probability_ignition"] = classifier.predict_proba(
                    batch[features.CLASSIFIER_FEATURES]
                )[:, 1]
                batch["alert"] = batch["probability_ignition"] >= threshold
                st.dataframe(batch)
                st.download_button(
                    "Télécharger les prédictions",
                    batch.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv",
                    mime="text/csv",
                )

# --------------------------------------------------------------------- Types of fire weather
with tab_clusters:
    clustering, card = load_model("fire-weather-clusters")
    if clustering is None:
        no_model_warning()
    else:
        reference = load_training_reference()
        labels = pd.Series(
            clustering.predict(reference[features.CLUSTER_FEATURES]), index=reference.index
        )
        names = labels.map(cluster_name)
        st.write(
            f"{card['params']['n_clusters']} types de temps trouvés par {card['params']['model']} "
            f"sur la météo seule (10 variables, jamais l'étiquette), années "
            f"{card['params']['train_from'][:4]}-{card['params']['train_to'][:4]}. Silhouette "
            f"{card['metrics']['silhouette']:.2f}, "
            f"stabilité {card['metrics']['stability_ari']:.2f}."
        )
        left, right = st.columns(2)
        with left.container(border=True):
            st.subheader("Profil moyen de chaque type")
            profile = reference[features.CLUSTER_FEATURES].groupby(names).mean().T
            profile["unité"] = ["mm", "mm", "jours", "°C", "%", "kPa", "m/s", "%", "%", "-"]
            st.dataframe(profile.round(2))
        with right.container(border=True):
            st.subheader("Part des séquences avec départ de feu, par type")
            st.bar_chart(
                reference["ignition"].groupby(names).mean(),
                color=FIRE,
                x_label="Type de temps",
                y_label="Part des séquences",
            )
            st.caption("L'étiquette n'a servi qu'après coup, pour décrire les groupes.")

        with st.container(border=True):
            st.subheader("Quand chaque type apparaît (sites surveillés)")
            site_labels = site_days.assign(
                type=pd.Series(clustering.predict(site_days[features.CLUSTER_FEATURES])).map(
                    cluster_name
                )
            )
            months = site_labels["date"].dt.to_period("M").astype(str)
            st.bar_chart(
                pd.crosstab(months, site_labels["type"]),
                color=[
                    CLUSTER_COLOURS.get(name, ASH) for name in sorted(site_labels["type"].unique())
                ],
                x_label="Mois",
                y_label="Nombre de jours-sites",
            )

        st.subheader("Quel type de temps pour un site et un jour ?")
        left, right = st.columns(2)
        site = left.selectbox("Site ", sorted(site_labels["site"].unique()))
        chosen = site_labels[site_labels["site"] == site].sort_values("date", ascending=False)
        day = right.selectbox("Jour ", list(chosen["date"]), format_func=lambda d: f"{d:%d/%m/%Y}")
        kind = chosen.loc[chosen["date"] == day, "type"].iloc[0]
        st.write(f"{site}, le {day:%d/%m/%Y} : **{kind}**.")

# ------------------------------------------------------------------------------- Monitoring
with tab_monitoring:
    complete = completeness(daily)
    col1, col2, col3 = st.columns(3)
    col1.metric("Lignes (site × jour)", f"{len(daily):,}".replace(",", " "), border=True)
    col2.metric("Âge du dernier jour", f"{fresh['age_hours']:.0f} h", border=True)
    col3.metric("Jours-sites manquants sur 30 jours", complete["missing_site_days"], border=True)

    if not MONITORING.exists():
        st.info("Pas encore de rapport. Lancer `python -m wildfire_pipeline.monitoring`.")
    else:
        summary = json.loads(MONITORING.read_text(encoding="utf-8"))
        st.subheader("Dérive : 30 derniers jours contre les mêmes jours un an plus tôt")
        st.caption(
            f"Calculé le {summary['generated_at'][:16].replace('T', ' ')} UTC. Score : distance "
            "de Wasserstein normalisée entre les deux périodes (seuil 0,1). Une dérive est un "
            "signal à examiner, pas une panne."
        )
        drift = pd.DataFrame(summary["drift"]).T.rename_axis("colonne").reset_index()
        st.dataframe(
            drift,
            hide_index=True,
            column_config={
                "score": st.column_config.ProgressColumn(
                    "score", format="%.2f", min_value=0, max_value=1
                ),
                "threshold": st.column_config.NumberColumn("seuil"),
                "drifted": st.column_config.CheckboxColumn("dérive"),
            },
        )
        if "classifier_performance" in summary:
            perf = summary["classifier_performance"]
            st.subheader(
                f"Classifieur sur les données nouvelles ({perf['period'][0]} → "
                f"{perf['period'][1]}, jamais vues)"
            )
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "ROC-AUC",
                f"{perf['roc_auc']:.3f}",
                f"{perf['roc_auc'] - perf['card_roc_auc']:+.3f} vs fiche",
                border=True,
            )
            col2.metric(
                "PR-AUC",
                f"{perf['pr_auc']:.3f}",
                f"{perf['pr_auc'] - perf['card_pr_auc']:+.3f} vs fiche",
                border=True,
            )
            col3.metric(
                "Rappel",
                f"{perf['recall']:.2f}",
                f"{perf['recall'] - perf['card_recall']:+.2f} vs fiche",
                border=True,
            )
            col4.metric(
                "Part de départs de feu",
                f"{perf['ignition_rate']:.0%}",
                f"{perf['ignition_rate'] - perf['card_ignition_rate']:+.0%} vs test",
                delta_color="off",
                border=True,
            )
            st.caption(
                f"Contrôle bloquant : ROC-AUC ≥ {perf['min_roc_auc']}. La ROC-AUC ne dépend pas "
                "de la part de départs de feu ; PR-AUC, précision et rappel, si."
            )
        if "cluster_shares" in summary:
            st.subheader("Part de chaque type de temps")
            shares = pd.DataFrame(summary["cluster_shares"]).fillna(0)
            shares.index = [cluster_name(int(i)) for i in shares.index]
            shares = shares.rename(
                columns={
                    "training": "apprentissage 2014-2021",
                    "new_data": "données nouvelles 2024-2025",
                    "sites_last_year": "sites, mêmes jours un an plus tôt",
                    "sites_recent": "sites, 30 derniers jours",
                }
            )
            st.dataframe(shares.style.format("{:.0%}"))
        if "cluster_check" in summary:
            check = summary["cluster_check"]
            st.caption(
                "Clustering revérifié sur les données nouvelles : plus petit type "
                f"{check['smallest_cluster_share']:.0%} "
                f"(minimum {check['min_cluster_share']:.0%}), "
                f"stabilité {check['refit_ari']:.2f} quand on le réentraîne sur cette période "
                f"(minimum {check['min_refit_ari']}). Contrôle bloquant."
            )
        if "data_quality" in summary:
            st.subheader("Qualité des tables exportées avec les modèles")
            st.dataframe(
                pd.DataFrame(summary["data_quality"]).T.rename(
                    columns={
                        "rows": "séquences",
                        "missing_values": "valeurs manquantes",
                        "duplicate_sequences": "doublons",
                        "schema_problems": "refus du schéma",
                    }
                )
            )
