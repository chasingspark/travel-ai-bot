import httpx
import os
import uuid
import time
import requests
from flask import Flask, render_template, request, jsonify, session
from openai import OpenAI

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "замени-на-случайную-строку")

# ===== Настройки GigaChat =====
GIGACHAT_AUTH_KEY = os.environ.get("GIGACHAT_AUTH_KEY", "")
GIGACHAT_SCOPE = os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
GIGACHAT_MODEL = os.environ.get("GIGACHAT_MODEL", "GigaChat")

if not GIGACHAT_AUTH_KEY:
    raise RuntimeError(
        "Не задан GIGACHAT_AUTH_KEY. Добавь переменную окружения "
        "с ключом из Sber Developers Studio."
    )

# Кэш токена (живёт 30 минут)
_token_cache = {"token": None, "expires_at": 0}


def get_gigachat_token() -> str:
    """Меняет Authorization Key на Access Token. Кэширует до истечения."""
    now = time.time()
    if _token_cache["token"] and now < _token_cache["expires_at"] - 60:
        return _token_cache["token"]

    url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "RqUID": str(uuid.uuid4()),
        "Authorization": f"Basic {GIGACHAT_AUTH_KEY}",
    }
    data = {"scope": GIGACHAT_SCOPE}

    resp = requests.post(url, headers=headers, data=data, timeout=30, verify=False)
    resp.raise_for_status()
    result = resp.json()

    _token_cache["token"] = result["access_token"]
    _token_cache["expires_at"] = result["expires_at"] / 1000  # мс → сек
    return _token_cache["token"]


def get_client() -> OpenAI:
    """Создаёт клиент OpenAI SDK с актуальным токеном GigaChat."""
    return OpenAI(
        api_key=get_gigachat_token(),
        base_url="https://gigachat.devices.sberbank.ru/api/v1",
        http_client=httpx.Client(verify=False),
    )
# ===== Системный промпт =====
SYSTEM_PROMPT = """Ты — опытный тревел-планер. Помогай пользователю планировать путешествия.

Правила:
1. Если не хватает данных (куда, когда, бюджет, интересы) — задай 2-3 уточняющих вопроса.
2. Когда информации достаточно — составь план: маршрут по дням, что посмотреть, где поесть, как добраться, примерный бюджет.
3. Учитывай бюджет. Если он маленький — предлагай экономные варианты.
4. Отвечай на русском, структурированно, с эмодзи.
5. Не выдумывай точные цены и часы работы — говори «примерно», «уточните на месте».
6. По визам, безопасности, транспорту — давай практичные советы."""

# История диалогов: {session_id: [messages]}
histories = {}


def get_history():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    sid = session["sid"]
    if sid not in histories:
        histories[sid] = [{"role": "system", "content": SYSTEM_PROMPT}]
    return histories[sid]


def chat_with_ai(user_message: str) -> str:
    history = get_history()
    history.append({"role": "user", "content": user_message})

    # GigaChat требует, чтобы system prompt был первым сообщением и не дублировался
    trimmed = [history[0]] + history[1:][-20:]

    client = get_client()
    response = client.chat.completions.create(
        model=GIGACHAT_MODEL,
        messages=trimmed,
        temperature=0.7,
        max_tokens=1500,
    )
    reply = response.choices[0].message.content
    history.append({"role": "assistant", "content": reply})
    return reply

# ===== Маршруты =====
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"reply": "Напиши что-нибудь 🙂"})
    try:
        return jsonify({"reply": chat_with_ai(user_message)})
    except Exception as e:
        return jsonify({"reply": f"Ошибка ИИ: {str(e)}"})


@app.route("/reset", methods=["POST"])
def reset():
    h = get_history()
    h.clear()
    h.append({"role": "system", "content": SYSTEM_PROMPT})
    return jsonify({"ok": True})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
