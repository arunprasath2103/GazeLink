"""
communication_data.py
─────────────────────
All the symbols, categories and quick-phrases shown in the
Gazelink communication board.

To add your own:
  • Add a new key to SYMBOL_CATEGORIES with a list of symbol dicts.
  • Each symbol dict needs "symbol" (emoji), "label" (short text),
    and "phrase" (what gets spoken / typed).
"""

# ─── Symbol Board Categories ──────────────────────────────────────────────────

SYMBOL_CATEGORIES = {
    "🙋 Greetings": [
        {"symbol": "👋", "label": "Hello",      "phrase": "Hello! How are you?"},
        {"symbol": "😊", "label": "Good",        "phrase": "I am doing good, thank you."},
        {"symbol": "👍", "label": "Yes",          "phrase": "Yes."},
        {"symbol": "👎", "label": "No",           "phrase": "No."},
        {"symbol": "🙏", "label": "Please",       "phrase": "Please."},
        {"symbol": "💙", "label": "Thank you",    "phrase": "Thank you so much!"},
        {"symbol": "😔", "label": "Sorry",        "phrase": "I am sorry."},
        {"symbol": "🤝", "label": "Bye",          "phrase": "Goodbye! Take care."},
    ],

    "🏥 Needs": [
        {"symbol": "💧", "label": "Water",        "phrase": "I need some water, please."},
        {"symbol": "🍽️", "label": "Food",         "phrase": "I am hungry. I would like to eat something."},
        {"symbol": "🚻", "label": "Bathroom",     "phrase": "I need to use the bathroom."},
        {"symbol": "😴", "label": "Sleep",         "phrase": "I am tired. I would like to rest."},
        {"symbol": "💊", "label": "Medicine",     "phrase": "I need my medicine, please."},
        {"symbol": "🆘", "label": "Help",          "phrase": "I need help!"},
        {"symbol": "😣", "label": "Pain",          "phrase": "I am in pain. Please help me."},
        {"symbol": "🌡️", "label": "Sick",          "phrase": "I am not feeling well."},
    ],

    "😊 Emotions": [
        {"symbol": "😄", "label": "Happy",         "phrase": "I am feeling happy."},
        {"symbol": "😢", "label": "Sad",           "phrase": "I am feeling sad."},
        {"symbol": "😡", "label": "Angry",         "phrase": "I am feeling angry."},
        {"symbol": "😰", "label": "Scared",        "phrase": "I am scared."},
        {"symbol": "😩", "label": "Frustrated",    "phrase": "I am feeling frustrated."},
        {"symbol": "😌", "label": "Calm",          "phrase": "I am feeling calm."},
        {"symbol": "🤩", "label": "Excited",       "phrase": "I am very excited!"},
        {"symbol": "😔", "label": "Lonely",        "phrase": "I am feeling lonely."},
    ],

    "🎬 Activities": [
        {"symbol": "📺", "label": "TV",            "phrase": "I want to watch TV."},
        {"symbol": "🎵", "label": "Music",         "phrase": "I want to listen to music."},
        {"symbol": "📞", "label": "Call",          "phrase": "I want to make a phone call."},
        {"symbol": "📖", "label": "Read",          "phrase": "I would like to read something."},
        {"symbol": "🚶", "label": "Walk",          "phrase": "I want to go for a walk."},
        {"symbol": "💻", "label": "Computer",      "phrase": "I would like to use the computer."},
        {"symbol": "🌳", "label": "Outside",       "phrase": "I want to go outside."},
        {"symbol": "🛁", "label": "Bath",          "phrase": "I would like to take a bath."},
    ],

    "❓ Questions": [
        {"symbol": "🕐", "label": "What time?",    "phrase": "What time is it?"},
        {"symbol": "👤", "label": "Who?",          "phrase": "Who is here with me?"},
        {"symbol": "📍", "label": "Where?",        "phrase": "Where are we going?"},
        {"symbol": "📅", "label": "When?",         "phrase": "When is this happening?"},
        {"symbol": "❓", "label": "Why?",          "phrase": "Why is this happening?"},
        {"symbol": "💰", "label": "How much?",     "phrase": "How much does this cost?"},
        {"symbol": "✅", "label": "What next?",    "phrase": "What should I do next?"},
        {"symbol": "💡", "label": "How?",          "phrase": "How do I do this?"},
    ],

    "🚨 Emergency": [
        {"symbol": "🚨", "label": "Emergency",     "phrase": "EMERGENCY! I need help right now!"},
        {"symbol": "🏥", "label": "Hospital",      "phrase": "I need to go to the hospital immediately."},
        {"symbol": "📞", "label": "Call 112",      "phrase": "Please call emergency services now!"},
        {"symbol": "😵", "label": "Dizzy",         "phrase": "I am feeling very dizzy."},
        {"symbol": "❤️", "label": "Chest pain",   "phrase": "I have chest pain. Please help!"},
        {"symbol": "😤", "label": "Breathing",     "phrase": "I am having trouble breathing."},
        {"symbol": "🤒", "label": "Fever",         "phrase": "I have a fever and feel very unwell."},
        {"symbol": "👨‍⚕️", "label": "Doctor",       "phrase": "I need to see a doctor immediately."},
    ],
}

# ─── Quick-access phrases (shown in the sidebar) ──────────────────────────────

QUICK_PHRASES = [
    "I need help.",
    "Yes, please.",
    "No, thank you.",
    "I don't understand.",
    "Please repeat that.",
    "I am tired.",
    "I need a break.",
    "Can you help me, please?",
    "I am feeling better now.",
    "Please wait for a moment.",
]

# ─── Alphabet & Number boards (for text spelling) ─────────────────────────────

ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUMBERS  = [str(i) for i in range(10)]
SPECIAL_CHARS = ["SPACE", "DELETE", "CLEAR", "SPEAK"]
