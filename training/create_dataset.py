import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

random.seed(42)

OUT_DIR = Path("data")
N_TRAIN = 3000
N_VAL = 300

CATEGORIES = [
    "login_access",
    "billing_refund",
    "billing_invoice",
    "subscription_plan",
    "bug_report",
    "performance",
    "integration_api",
    "data_privacy",
    "feature_request",
    "how_to",
    "account_security",
    "other",
]

PRIORITIES = ["low", "medium", "high", "urgent"]
SENTIMENTS = ["calm", "frustrated", "angry"]
LANGS = ["en", "fr"]

# ----------------------------
# Rubrics (make labels learnable)
# ----------------------------
RUBRIC = {
    "priority": {
        "urgent": [
            "locked out", "can’t log in", "cannot login", "2FA rejected", "payment failed",
            "production down", "outage", "security breach", "account hacked", "data leak",
            "API down", "service unavailable", "cannot access", "SLA breach"
        ],
        "high": [
            "multiple users affected", "team blocked", "deadline today", "critical issue",
            "major impact", "billing blocked", "cannot deploy", "integration broken"
        ],
        "medium": [
            "how do I", "can you help", "question", "issue started yesterday",
            "intermittent", "sometimes", "minor bug", "workaround exists"
        ],
        "low": [
            "feature request", "nice to have", "suggestion", "when you have time",
            "documentation", "pricing question", "not urgent"
        ],
    },
    "sentiment": {
        "angry": [
            "unacceptable", "this is ridiculous", "furious", "angry", "worst",
            "I’m done", "cancel", "lawsuit", "ASAP!!!", "NOW", "immediately!!!"
        ],
        "frustrated": [
            "I tried", "still not working", "again", "for hours", "for days",
            "please help", "I’m stuck", "confusing", "keeps happening"
        ],
        "calm": [
            "please", "thank you", "could you", "I would like", "when possible",
            "appreciate", "kind regards", "bonjour", "merci"
        ],
    }
}

# Simple FR cue mapping (helps the model learn FR sentiment/priority too)
FR_CUES = {
    "urgent": ["bloqué", "impossible de me connecter", "2FA refusé", "panne", "incident", "urgent", "compte piraté"],
    "high": ["impact important", "équipe bloquée", "délai aujourd’hui", "critique"],
    "medium": ["question", "aide", "depuis hier", "intermittent", "parfois"],
    "low": ["suggestion", "fonctionnalité", "pas urgent", "quand vous pouvez"],
    "angry": ["inadmissible", "furieux", "c’est n’importe quoi", "j’annule", "immédiatement !!!"],
    "frustrated": ["j’ai essayé", "ça ne marche toujours pas", "encore", "depuis des heures", "je suis bloqué"],
    "calm": ["bonjour", "merci", "s’il vous plaît", "cordialement", "quand possible"],
}

# ----------------------------
# Templates (EN + FR)
# ----------------------------
TEMPLATES = {
    "login_access": {
        "en": [
            "Subject: Locked out\n\nHi, I {cannot_login} since {time_ref}. My {auth_issue}. {browsers}. {emotion_line}",
            "Subject: Login blocked\n\nHello, {cannot_login}. {auth_issue}. {emotion_line}"
        ],
        "fr": [
            "Objet : Connexion impossible\n\nBonjour, {cannot_login_fr} depuis {time_ref_fr}. Mon {auth_issue_fr}. {browsers_fr}. {emotion_line_fr}",
            "Objet : Compte bloqué\n\nBonjour, {cannot_login_fr}. {auth_issue_fr}. {emotion_line_fr}"
        ]
    },
    "billing_invoice": {
        "en": [
            "Subject: Invoice\n\nHi, I need to download my invoice for {month}. Also, please update the billing email. {emotion_line}",
            "Subject: Billing invoice request\n\nHello, can you send me the invoice/receipt for {month}? {emotion_line}"
        ],
        "fr": [
            "Objet : Facture\n\nBonjour, je souhaite télécharger la facture de {month_fr} et modifier l’email de facturation. {emotion_line_fr}",
            "Objet : Demande de facture\n\nBonjour, pouvez-vous m’envoyer la facture/reçu de {month_fr} ? {emotion_line_fr}"
        ]
    },
    "billing_refund": {
        "en": [
            "Subject: Refund\n\nHi, I want a refund for the charge on {date}. The payment was taken but {problem}. {emotion_line}",
            "Subject: Refund request\n\nHello, please refund my last payment. {problem}. {emotion_line}"
        ],
        "fr": [
            "Objet : Remboursement\n\nBonjour, je souhaite un remboursement pour le paiement du {date_fr}. {problem_fr}. {emotion_line_fr}",
            "Objet : Demande de remboursement\n\nBonjour, merci de rembourser mon dernier paiement. {problem_fr}. {emotion_line_fr}"
        ]
    },
    "integration_api": {
        "en": [
            "Subject: API 401\n\nOur requests return 401 since {time_ref}. We did not change anything. {emotion_line}",
            "Subject: Webhook failing\n\nWebhooks fail with {code}. {emotion_line}"
        ],
        "fr": [
            "Objet : API 401\n\nNos requêtes renvoient 401 depuis {time_ref_fr}. Nous n’avons rien changé. {emotion_line_fr}",
            "Objet : Webhook en échec\n\nLes webhooks échouent avec {code}. {emotion_line_fr}"
        ]
    },
    "bug_report": {
        "en": [
            "Subject: Bug report\n\nI found a bug: {bug_desc}. Steps: {steps}. Expected: {expected}. Actual: {actual}. {emotion_line}",
        ],
        "fr": [
            "Objet : Bug\n\nJ’ai trouvé un bug : {bug_desc_fr}. Étapes : {steps_fr}. Attendu : {expected_fr}. Observé : {actual_fr}. {emotion_line_fr}",
        ]
    },
    "how_to": {
        "en": [
            "Subject: How to\n\nHow do I {how_action}? I’m on the {plan} plan. {emotion_line}",
        ],
        "fr": [
            "Objet : Comment faire\n\nComment {how_action_fr} ? Je suis sur l’offre {plan}. {emotion_line_fr}",
        ]
    },
    "feature_request": {
        "en": [
            "Subject: Feature request\n\nIt would be nice to have {feature}. Not urgent. {emotion_line}",
        ],
        "fr": [
            "Objet : Suggestion\n\nCe serait bien d’avoir {feature_fr}. Ce n’est pas urgent. {emotion_line_fr}",
        ]
    },
    "performance": {
        "en": [
            "Subject: Slow app\n\nThe dashboard is slow since {time_ref}. Pages take {seconds}s to load. {emotion_line}",
        ],
        "fr": [
            "Objet : Lenteur\n\nLe tableau de bord est lent depuis {time_ref_fr}. Les pages mettent {seconds}s à charger. {emotion_line_fr}",
        ]
    },
    "account_security": {
        "en": [
            "Subject: Possible compromise\n\nI think my account is compromised. I see {security_signal}. {emotion_line}",
        ],
        "fr": [
            "Objet : Sécurité\n\nJe pense que mon compte a été piraté. Je vois {security_signal_fr}. {emotion_line_fr}",
        ]
    },
    "other": {
        "en": ["Subject: Question\n\nHi, I have a question about {topic}. {emotion_line}"],
        "fr": ["Objet : Question\n\nBonjour, j’ai une question à propos de {topic_fr}. {emotion_line_fr}"],
    },
}

# ----------------------------
# Helpers
# ----------------------------
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]

def choose_language() -> str:
    return random.choice(LANGS)

def choose_category() -> str:
    # Slight balancing: billing_refund + billing_invoice are common in SaaS
    weights = {
        "login_access": 1.1,
        "billing_refund": 1.2,
        "billing_invoice": 1.2,
        "integration_api": 1.1,
        "bug_report": 1.0,
        "how_to": 1.0,
        "feature_request": 0.7,
        "performance": 0.8,
        "subscription_plan": 0.7,
        "data_privacy": 0.6,
        "account_security": 0.8,
        "other": 0.6,
    }
    cats = list(weights.keys())
    probs = [weights[c] for c in cats]
    s = sum(probs)
    probs = [p/s for p in probs]
    return random.choices(cats, probs, k=1)[0]

def pick_priority(lang: str, category: str, text: str) -> str:
    # Rule-based by cues (learnable)
    txt = text.lower()
    if lang == "fr":
        for p in ["urgent", "high", "medium", "low"]:
            for cue in FR_CUES.get(p, []):
                if cue in txt:
                    return "urgent" if p == "urgent" else ("high" if p == "high" else ("medium" if p == "medium" else "low"))

    # category overrides (security/login usually higher)
    if category in ["account_security"]:
        return "urgent"
    if category in ["login_access"] and ("locked out" in txt or "2fa" in txt or "cannot login" in txt or "can’t log in" in txt):
        return "urgent"

    # generic cue scan
    if any(c in txt for c in RUBRIC["priority"]["urgent"]):
        return "urgent"
    if any(c in txt for c in RUBRIC["priority"]["high"]):
        return "high"
    if any(c in txt for c in RUBRIC["priority"]["low"]):
        return "low"
    return "medium"

def pick_sentiment(lang: str, text: str) -> str:
    txt = text.lower()
    if lang == "fr":
        if any(cue in txt for cue in FR_CUES["angry"]):
            return "angry"
        if any(cue in txt for cue in FR_CUES["frustrated"]):
            return "frustrated"
        if any(cue in txt for cue in FR_CUES["calm"]):
            return "calm"

    # EN/general
    if any(c in txt for c in RUBRIC["sentiment"]["angry"]):
        return "angry"
    if any(c in txt for c in RUBRIC["sentiment"]["frustrated"]):
        return "frustrated"
    return "calm"

def confidence_from_difficulty(category: str, priority: str) -> float:
    base = 0.72
    if category in ["other", "feature_request", "data_privacy"]:
        base -= 0.08
    if priority == "urgent":
        base += 0.05
    return max(0.55, min(0.95, base + random.uniform(-0.08, 0.08)))

def missing_info_by_category(category: str, lang: str) -> List[str]:
    
    en = {
        "login_access": ["Account email", "Whether SSO is enabled", "Approximate time it started"],
        "billing_invoice": ["Invoice month", "Billing email to set"],
        "billing_refund": ["Transaction ID", "Reason for refund", "Charge date"],
        "integration_api": ["Endpoint", "HTTP status/body", "Request ID (if available)"],
        "bug_report": ["Steps to reproduce", "Expected vs actual", "Screenshot (optional)"],
        "how_to": ["Goal", "Current plan", "Where you got stuck"],
        "performance": ["Which page is slow", "Time range", "Screenshot (optional)"],
        "account_security": ["Suspicious activity details", "Last successful login time", "IP/location (if known)"],
        "other": ["More details", "Account email"],
    }
    fr = {
        "login_access": ["Email du compte", "SSO activé ou non", "Heure approximative du début"],
        "billing_invoice": ["Mois de la facture", "Email de facturation à définir"],
        "billing_refund": ["ID de transaction", "Raison du remboursement", "Date du paiement"],
        "integration_api": ["Endpoint", "Code/erreur HTTP", "Request ID (si disponible)"],
        "bug_report": ["Étapes de reproduction", "Attendu vs observé", "Capture (optionnel)"],
        "how_to": ["Objectif", "Offre actuelle", "Où vous êtes bloqué"],
        "performance": ["Page concernée", "Période", "Capture (optionnel)"],
        "account_security": ["Détails de l’activité suspecte", "Dernière connexion", "IP/lieu (si connu)"],
        "other": ["Plus de détails", "Email du compte"],
    }
    return (fr if lang == "fr" else en).get(category, (fr if lang == "fr" else en)["other"])

def draft_reply(category: str, lang: str, priority: str) -> str:
    if lang == "fr":
        opening = "Bonjour ! Merci pour votre message. "
        urgency = "On priorise ce sujet immédiatement. " if priority == "urgent" else ""
        closing = "Dès que j’ai ces informations, je reviens vers vous avec la suite."
        if category == "billing_invoice":
            body = "Je peux vous aider à récupérer la facture et à mettre à jour l’email de facturation. "
        elif category == "billing_refund":
            body = "Je peux vérifier le paiement et confirmer l’éligibilité au remboursement. "
        elif category == "login_access":
            body = "Je vais vous aider à retrouver l’accès à votre compte. "
        elif category == "integration_api":
            body = "Je vais vérifier ce qui cause l’erreur côté API. "
        else:
            body = "Je vais regarder ça avec vous. "
        return opening + urgency + body + closing

    opening = "Hi! Thanks for reaching out. "
    urgency = "We’ll prioritize this right away. " if priority == "urgent" else ""
    closing = "Once I have that, I’ll share the next steps."
    if category == "billing_invoice":
        body = "I can help you download the invoice and update your billing email. "
    elif category == "billing_refund":
        body = "I can check the charge and confirm refund eligibility. "
    elif category == "login_access":
        body = "I’ll help you regain access to your account. "
    elif category == "integration_api":
        body = "I’ll look into the API authorization failure. "
    else:
        body = "I’ll help you with this. "
    return opening + urgency + body + closing

def system_prompt_with_rubric() -> str:
    
    return (
        "You are a SaaS customer support agent. "
        "Return ONLY a JSON object with keys: language, category, priority, sentiment, confidence, missing_info, reply.\n\n"
        "Priority rubric:\n"
        "- urgent: account locked out, security compromise, outage/production down, payment failed, cannot access.\n"
        "- high: major impact, multiple users affected, critical deadline.\n"
        "- medium: normal issues/questions.\n"
        "- low: feature request / not urgent.\n\n"
        "Sentiment rubric:\n"
        "- angry: threats to cancel, strong negative language, ALL CAPS, exclamation.\n"
        "- frustrated: tried multiple steps, still not working, repeated issue.\n"
        "- calm: polite/neutral.\n"
    )

def fill(template: str, lang: str) -> str:
    
    month = random.choice(MONTHS_EN)
    month_fr = random.choice(MONTHS_FR)
    time_ref = random.choice(["this morning", "today", "yesterday", "last night"])
    time_ref_fr = random.choice(["ce matin", "aujourd’hui", "hier", "la nuit dernière"])
    seconds = random.choice([3, 5, 8, 12])
    code = random.choice(["401", "403", "500"])
    date = random.choice(["2026-01-12", "2026-01-25", "2026-02-02"])
    date_fr = random.choice(["12/01/2026", "25/01/2026", "02/02/2026"])

    cannot_login = random.choice(["can’t log in", "cannot login", "am locked out"])
    cannot_login_fr = random.choice(["je n’arrive pas à me connecter", "connexion impossible", "mon compte est bloqué"])

    auth_issue = random.choice(["2FA codes are rejected", "SSO login fails", "password reset link doesn’t work"])
    auth_issue_fr = random.choice(["les codes 2FA sont refusés", "la connexion SSO échoue", "le lien de réinitialisation ne marche pas"])

    browsers = random.choice(["I tried Chrome and Edge.", "I tried Safari and Chrome.", "I tried incognito mode."])
    browsers_fr = random.choice(["J’ai essayé Chrome et Edge.", "J’ai essayé Safari et Chrome.", "J’ai essayé en navigation privée."])

    bug_desc = random.choice(["the export button does nothing", "settings page crashes", "search returns empty results"])
    bug_desc_fr = random.choice(["le bouton d’export ne fait rien", "la page paramètres plante", "la recherche ne retourne rien"])
    steps = random.choice(["1) Open dashboard 2) Click Export", "1) Go to Settings 2) Save changes", "1) Search for any user"])
    steps_fr = random.choice(["1) Ouvrir le tableau de bord 2) Cliquer sur Export", "1) Aller aux paramètres 2) Enregistrer", "1) Rechercher un utilisateur"])
    expected = random.choice(["a file downloads", "changes are saved", "results are shown"])
    expected_fr = random.choice(["un fichier se télécharge", "les changements sont enregistrés", "les résultats s’affichent"])
    actual = random.choice(["nothing happens", "it crashes", "it shows an error"])
    actual_fr = random.choice(["rien ne se passe", "ça plante", "ça affiche une erreur"])

    how_action = random.choice(["invite teammates", "enable SSO", "export data", "set up webhooks"])
    how_action_fr = random.choice(["inviter des collègues", "activer le SSO", "exporter des données", "configurer des webhooks"])

    feature = random.choice(["a dark mode", "SAML for Pro plan", "bulk user import", "custom roles"])
    feature_fr = random.choice(["un mode sombre", "SAML pour l’offre Pro", "import d’utilisateurs en masse", "rôles personnalisés"])

    plan = random.choice(["Free", "Pro", "Enterprise"])
    topic = random.choice(["pricing", "workspace settings", "data export", "SLAs"])
    topic_fr = random.choice(["tarifs", "paramètres d’espace de travail", "export des données", "SLA"])

    security_signal = random.choice(["logins from unknown locations", "password changed without my action", "new API keys created"])
    security_signal_fr = random.choice(["des connexions depuis des lieux inconnus", "mot de passe modifié sans action", "nouvelles clés API créées"])

    # Emotion lines: insert learnable cues (priority/sentiment)
    emotion_line = random.choice([
        "This is unacceptable — fix it NOW!!!",         # angry
        "I tried everything and it’s still not working.",# frustrated
        "Thanks in advance, appreciate your help.",      # calm
        "Please help, I’ve been stuck for hours.",        # frustrated
        "If this isn’t resolved, I will cancel.",         # angry
    ])
    emotion_line_fr = random.choice([
        "C’est inadmissible — corrigez ça immédiatement !!!",  # angry
        "J’ai essayé plusieurs fois et ça ne marche toujours pas.", # frustrated
        "Merci d’avance pour votre aide.",                     # calm
        "Je suis bloqué depuis des heures, merci.",             # frustrated
        "Sinon j’annule mon abonnement.",                       # angry
    ])

    problem = random.choice(["I was charged twice", "I can’t access the invoice portal", "the charge looks wrong"])
    problem_fr = random.choice(["j’ai été débité deux fois", "je n’accède pas au portail de facturation", "le paiement semble incorrect"])

    
    return template.format(
        month=month,
        month_fr=month_fr,
        time_ref=time_ref,
        time_ref_fr=time_ref_fr,
        seconds=seconds,
        code=code,
        date=date,
        date_fr=date_fr,
        cannot_login=cannot_login,
        cannot_login_fr=cannot_login_fr,
        auth_issue=auth_issue,
        auth_issue_fr=auth_issue_fr,
        browsers=browsers,
        browsers_fr=browsers_fr,
        bug_desc=bug_desc,
        bug_desc_fr=bug_desc_fr,
        steps=steps,
        steps_fr=steps_fr,
        expected=expected,
        expected_fr=expected_fr,
        actual=actual,
        actual_fr=actual_fr,
        how_action=how_action,
        how_action_fr=how_action_fr,
        plan=plan,
        feature=feature,
        feature_fr=feature_fr,
        topic=topic,
        topic_fr=topic_fr,
        security_signal=security_signal,
        security_signal_fr=security_signal_fr,
        emotion_line=emotion_line,
        emotion_line_fr=emotion_line_fr,
        problem=problem,
        problem_fr=problem_fr,
    )

def make_row(category: str, lang: str) -> Dict:
    
    cat_templates = TEMPLATES.get(category, TEMPLATES["other"])
    template = random.choice(cat_templates[lang])
    user_text = fill(template, lang)

    priority = pick_priority(lang, category, user_text)
    sentiment = pick_sentiment(lang, user_text)
    conf = confidence_from_difficulty(category, priority)
    missing = missing_info_by_category(category, lang)
    reply = draft_reply(category, lang, priority)

    response = {
        "language": lang,
        "category": category,
        "priority": priority,
        "sentiment": sentiment,
        "confidence": round(conf, 2),
        "missing_info": missing,
        "reply": reply,
    }

    messages = [
        {"role": "system", "content": system_prompt_with_rubric()},
        {"role": "user", "content": user_text},
    ]

    return {"messages": messages, "response": response}

def add_hard_negatives(rows: List[Dict], k: int = 300) -> None:
    """
    Add near-duplicate invoice/refund samples with minimal wording differences.
    This reduces billing_refund <-> billing_invoice confusion.
    """
    for _ in range(k):
        lang = choose_language()
        month = random.choice(MONTHS_EN) if lang == "en" else random.choice(MONTHS_FR)
        if lang == "en":
            base = f"Subject: Billing\n\nHi, I need help with my billing for {month}. "
            inv = base + "Please send the invoice/receipt. Thanks in advance, appreciate your help."
            ref = base + "Please refund my last charge. This is unacceptable — fix it NOW!!!"
        else:
            base = f"Objet : Facturation\n\nBonjour, j’ai besoin d’aide pour la facturation de {month}. "
            inv = base + "Pouvez-vous m’envoyer la facture/reçu ? Merci d’avance pour votre aide."
            ref = base + "Merci de rembourser mon dernier paiement. C’est inadmissible — corrigez ça immédiatement !!!"

        # invoice sample
        rows.append(make_row("billing_invoice", lang))
        rows[-1]["messages"][1]["content"] = inv
        rows[-1]["response"]["priority"] = pick_priority(lang, "billing_invoice", inv)
        rows[-1]["response"]["sentiment"] = pick_sentiment(lang, inv)

        # refund sample
        rows.append(make_row("billing_refund", lang))
        rows[-1]["messages"][1]["content"] = ref
        rows[-1]["response"]["priority"] = pick_priority(lang, "billing_refund", ref)
        rows[-1]["response"]["sentiment"] = pick_sentiment(lang, ref)

def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def print_distribution(rows: List[Dict], key: str, top: int = 10) -> None:
    from collections import Counter
    c = Counter(r["response"][key] for r in rows)
    print(f"\n{key} distribution (top):")
    for k, v in c.most_common(top):
        print(f"  {k:18s} {v}")

def main():
    # base rows
    all_rows: List[Dict] = []
    for _ in range(N_TRAIN + N_VAL):
        lang = choose_language()
        category = choose_category()
        all_rows.append(make_row(category, lang))

    # hard negatives
    add_hard_negatives(all_rows, k=250) 

    random.shuffle(all_rows)
    train = all_rows[:N_TRAIN]
    val = all_rows[N_TRAIN:N_TRAIN + N_VAL]

    write_jsonl(OUT_DIR / "train2.jsonl", train)
    write_jsonl(OUT_DIR / "val2.jsonl", val)

    print("Wrote:")
    print(f"  {OUT_DIR/'train2.jsonl'}  ({len(train)} rows)")
    print(f"  {OUT_DIR/'val2.jsonl'}    ({len(val)} rows)")

    print_distribution(train, "category")
    print_distribution(train, "priority")
    print_distribution(train, "sentiment")
    print_distribution(train, "language")

if __name__ == "__main__":
    main()
