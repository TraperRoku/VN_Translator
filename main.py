import sys
import os
import re
import threading
import queue
import json
import time
import numpy as np
from datetime import datetime
from time import perf_counter

from pynput.mouse import Button as MouseButton, Listener as MouseListener
from pynput.keyboard import Key as KeyboardKey, Listener as KeyboardListener
from PIL import ImageGrab

from PySide6.QtWidgets import *
from PySide6.QtCore import Qt, QTimer, QRect, Signal, QPoint, QPropertyAnimation, QEasingCurve
from PySide6.QtGui import QPainter, QColor, QPen, QLinearGradient, QFont, QFontDatabase, QPainterPath, QBrush

try:
    import easyocr
except ImportError:
    print("❌ pip install easyocr")
    sys.exit(1)

try:
    from deep_translator import GoogleTranslator
except ImportError:
    print("❌ pip install deep-translator")
    sys.exit(1)

try:
    import edge_tts
    import asyncio
    import pygame
    import tempfile

    TTS_AVAILABLE = True
    TTS_TYPE = "edge"
    print("✅ TTS: edge-tts")
except ImportError:
    try:
        import pyttsx3

        TTS_AVAILABLE = True
        TTS_TYPE = "pyttsx3"
        print("✅ TTS: pyttsx3")
    except ImportError:
        TTS_AVAILABLE = False
        print("⚠️ pip install edge-tts pygame")

DATA_FILE = 'eng_vocabulary.json'
SCAN_WIDTH = 500
SCAN_HEIGHT = 120
TRIGGER_KEY = MouseButton.x2
DEFINE_AREA_KEY = MouseButton.x1
FIXED_SCAN_KEY = KeyboardKey.f2
EXIT_KEY = KeyboardKey.esc

# Ile ostatnio widzianych słów trzymamy w słowniku (najstarsze/najrzadsze odpadają)
MAX_VOCAB_ENTRIES = 2000

# Minimalny odstęp między kolejnymi skanami, żeby szybkie X2-X2-X2
# nie odpalało kilku wątków OCR na raz
SELECTION_DEBOUNCE_SEC = 0.6

ui_queue = queue.Queue()

fixed_scan_area = None
is_defining_area = False
define_start = None

last_selection_trigger_ts = 0.0


# ─────────────────────────────────────────────
#  ENGINE
# ─────────────────────────────────────────────
class TranslatorEngine:
    def __init__(self):
        self.reader = None
        self.translator = None
        self.is_ready = False
        self.tts_enabled = TTS_AVAILABLE
        self.temp_dir = None

        # GoogleTranslator (deep_translator) nie jest gwarantowany jako
        # thread-safe. Przy dwóch zaznaczeniach z rzędu wątki OCR mogą
        # wywoływać translate() jednocześnie, co czasem psuje wynik albo
        # rzuca wyjątkiem w środku requestu. Serializujemy dostęp.
        self.translate_lock = threading.Lock()

        if TTS_AVAILABLE and TTS_TYPE == "edge":
            try:
                pygame.mixer.init()
                self.temp_dir = tempfile.mkdtemp(prefix="vn_tts_")
            except Exception as e:
                print(f"⚠️ {e}")
                self.tts_enabled = False

    def initialize(self):
        print("⏳ Ładowanie EasyOCR...")
        try:
            self.reader = easyocr.Reader(['en'], gpu=True)
            self.translator = GoogleTranslator(source='auto', target='pl')
            self.is_ready = True
            print("✅ Gotowe!")
            return True
        except Exception as e:
            print(f"❌ {e}")
            return False

    @staticmethod
    def clean_ocr_text(text: str, narrow_font: bool = False) -> str:
        """
        Usuwa śmieci z OCR:
          • liczby (samodzielne tokeny oraz cyfry wplecione w słowa-artefakty)
          • znaki specjalne: _ * ( ) % $ # @ ! ^ & + = [ ] { } | \\ / < > ~ ` " ;
          • tokeny krótsze niż 2 znaki (pojedyncze litery zostawione jeśli to 'a'/'I')
          • wielokrotne spacje
        Zostawia: litery, apostrofy (I'm, don't…), przecinki, kropki, ? !

        narrow_font=True: dodatkowo próbuje sklejać tokeny rozbite przez
        wąską czcionkę gry (np. "fast ly" -> "fastly", "walk ing" -> "walking"),
        gdzie wąskie litery typu i/l dają OCR-owi za duży odstęp i EasyOCR
        dzieli to na dwa "słowa".
        """
        # re importowane na poziomie modułu (na górze pliku) — ta metoda
        # i _merge_narrow_font_tokens obie z niego korzystają, więc lokalny
        # import tutaj by nie wystarczył dla tej drugiej.

        # 1. Zamień typowe błędy OCR cyfra→litera zanim wyrzucimy cyfry
        ocr_fixes = {
            '0': 'o', '1': 'l', '3': 'e', '4': 'a',
            '5': 's', '6': 'b', '7': 't', '8': 'B',
        }
        # Poprawiaj TYLKO gdy cyfra sąsiaduje z literami (= wewnątrz słowa)
        fixed = re.sub(
            r"(?<=[A-Za-z])[01345678](?=[A-Za-z])|(?<=[A-Za-z])[01345678]|[01345678](?=[A-Za-z])",
            lambda m: ocr_fixes.get(m.group(), m.group()),
            text
        )

        # 2. Usuń wszystkie pozostałe cyfry (samodzielne tokeny i resztki)
        fixed = re.sub(r'\d+', '', fixed)

        # 3. Usuń znaki specjalne (zostaw ' , . ? ! i spację)
        fixed = re.sub(r"[_\*\(\)%\$#@\^&\+=\[\]{}\|\\/<>~`\";:\-–—]", ' ', fixed)

        # 4. Sklejanie tokenów wąskiej czcionki — MUSI się dziać na surowych
        # tokenach, przed filtrem długości poniżej. W przeciwnym razie
        # jednoliterowe sufiksy typu "y" albo "s" ("happ y", "cat s")
        # zostałyby wyrzucone jako "śmieci" zanim zdążyłyby się skleić
        # z poprzednim słowem — to był błąd we wcześniejszej wersji.
        raw_tokens = fixed.split()
        if narrow_font:
            raw_tokens = TranslatorEngine._merge_narrow_font_tokens(raw_tokens)

        # 5. Wyczyść tokeny-śmieci: same spacje/interpunkcja bez liter
        clean_tokens = []
        for tok in raw_tokens:
            letters = re.sub(r"[^A-Za-z']", '', tok)
            # zostaw jeśli ma ≥2 litery ALBO to 'a' / 'I' / 'A'
            if len(letters) >= 2 or letters in ("a", "A", "I"):
                clean_tokens.append(tok)

        result = " ".join(clean_tokens)

        # 6. Normalizuj spacje i interpunkcję
        result = re.sub(r'\s([,\.?!])', r'\1', result)   # spacja przed interpunkcją
        result = re.sub(r'\s{2,}', ' ', result).strip()

        return result

    # Typowe angielskie sufiksy/końcówki, które wąska czcionka (dużo i/l)
    # zwykle odrywa jako "osobne słowo" przez zbyt duży odstęp między
    # wąskimi literami a resztą wyrazu.
    #
    # "ill" celowo pominięte — to zbyt częste samodzielne słowo (chory/źle),
    # sklejanie go dawałoby fałszywe trafienia typu "very ill" -> "veryill".
    #
    # "y" i "s" trzymamy tylko jako kandydatów jednoliterowych — obsługiwane
    # osobno niżej (_ONE_LETTER_SUFFIXES), bo wymagają dodatkowego warunku:
    # poprzedni token musi mieć ≥3 litery, inaczej zbyt łatwo skleimy dwa
    # prawdziwe krótkie słowa (np. "a y" czy podobne przypadkowe pary).
    _NARROW_SUFFIXES = {
        "ly", "ing", "ed", "er", "est", "ble", "ive", "ish",
        "ies", "'s", "'ll", "'d",
    }
    _ONE_LETTER_SUFFIXES = {"y", "s"}
    _MIN_BASE_LEN_FOR_ONE_LETTER_MERGE = 3

    @staticmethod
    def _merge_narrow_font_tokens(tokens):
        """
        Sklejamy token z następnym, jeśli następny wygląda jak oderwany
        sufiks (np. "fast" + "ly" -> "fastly", "walk" + "ing" -> "walking",
        "happ" + "y" -> "happy", "cat" + "s" -> "cats").

        Heurystyka celowo konserwatywna:
          • wieloliterowe sufiksy (ly/ing/ed/...) sklejamy zawsze, gdy
            następny token dokładnie pasuje do listy — te są na tyle
            specyficzne, że fałszywe trafienia są rzadkie
          • jednoliterowe "y"/"s" sklejamy TYLKO gdy poprzedni token ma
            ≥3 litery, żeby nie zlepić np. dwóch krótkich, niezależnych
            słów które przypadkiem stoją obok siebie
        """
        if len(tokens) < 2:
            return tokens

        merged = []
        i = 0
        while i < len(tokens):
            current = tokens[i]
            if i + 1 < len(tokens):
                nxt = tokens[i + 1]
                nxt_bare = nxt.lower().strip(".,!?")
                cur_bare = current.strip(".,!?")
                cur_letters_only = re.sub(r"[^A-Za-z]", '', current)

                # current nie ma interpunkcji na końcu i kończy się literą
                current_is_mergeable_base = (cur_bare == current and current[-1:].isalpha())

                should_merge = False
                if current_is_mergeable_base:
                    if nxt_bare in TranslatorEngine._NARROW_SUFFIXES:
                        should_merge = True
                    elif (
                        nxt_bare in TranslatorEngine._ONE_LETTER_SUFFIXES
                        and len(cur_letters_only) >= TranslatorEngine._MIN_BASE_LEN_FOR_ONE_LETTER_MERGE
                    ):
                        should_merge = True

                if should_merge:
                    merged.append(current + nxt)
                    i += 2
                    continue
            merged.append(current)
            i += 1
        return merged

    def process_image(self, img, narrow_font: bool = False):
        if not self.is_ready:
            return None, "System się ładuje..."
        try:
            results = self.reader.readtext(np.array(img), detail=0, paragraph=True)
            if not results:
                return None, None
            raw_text = " ".join(results)
            english_text = self.clean_ocr_text(raw_text, narrow_font=narrow_font)
            if len(english_text) < 3:
                return None, None
            # translate() serializowane, patrz komentarz przy self.translate_lock
            with self.translate_lock:
                polish_text = self.translator.translate(english_text)
            return english_text, polish_text
        except Exception as e:
            return "Błąd", str(e)

    async def _speak_edge(self, text):
        try:
            communicate = edge_tts.Communicate(text, "en-US-AriaNeural")
            temp_file = os.path.join(self.temp_dir, f"tts_{int(time.time() * 1000)}.mp3")
            await communicate.save(temp_file)
            try:
                pygame.mixer.music.stop()
                pygame.mixer.music.unload()
            except:
                pass
            pygame.mixer.music.load(temp_file)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                await asyncio.sleep(0.1)
            try:
                pygame.mixer.music.unload()
                await asyncio.sleep(0.2)
                os.remove(temp_file)
            except:
                pass
        except Exception as e:
            print(f"❌ TTS: {e}")

    def _speak_pyttsx3(self, text):
        try:
            temp_engine = pyttsx3.init()
            temp_engine.setProperty('rate', 160)
            voices = temp_engine.getProperty('voices')
            for voice in voices:
                if 'english' in voice.name.lower():
                    temp_engine.setProperty('voice', voice.id)
                    break
            temp_engine.say(text)
            temp_engine.runAndWait()
            del temp_engine
        except Exception as e:
            print(f"❌ TTS: {e}")

    def speak(self, text):
        if not self.tts_enabled or not text:
            return

        def tts_worker():
            try:
                if TTS_TYPE == "edge":
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(self._speak_edge(text))
                    loop.close()
                else:
                    self._speak_pyttsx3(text)
            except Exception as e:
                print(f"❌ {e}")

        # daemon=True żeby wiszący TTS (np. jeszcze trwające zapisywanie/
        # odtwarzanie mp3) nie blokował zamknięcia aplikacji.
        threading.Thread(target=tts_worker, daemon=True).start()

    def stop_speech(self):
        if TTS_TYPE == "edge":
            try:
                pygame.mixer.music.stop()
            except:
                pass


engine = TranslatorEngine()


# ─────────────────────────────────────────────
#  VOCABULARY
# ─────────────────────────────────────────────
class VocabularyManager:
    def __init__(self, data_file, max_entries=MAX_VOCAB_ENTRIES):
        self.data_file = data_file
        self.max_entries = max_entries
        self.vocabulary = self.load_data()

    def load_data(self):
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {}
        return {}

    def save_data(self):
        with open(self.data_file, 'w', encoding='utf-8') as f:
            json.dump(self.vocabulary, f, ensure_ascii=False, indent=2)

    def _prune_if_needed(self):
        """
        Trzymamy plik pod kontrolą: jeśli liczba wpisów przekroczy limit,
        wywalamy najstarsze/najrzadziej widziane (najniższy count, potem
        najstarszy last_seen), żeby plik nie rósł bez końca przy długim
        graniu.
        """
        if len(self.vocabulary) <= self.max_entries:
            return

        items = list(self.vocabulary.items())
        items.sort(key=lambda x: (x[1].get('count', 0), x[1].get('last_seen', '')))
        to_remove = len(items) - self.max_entries
        for word, _ in items[:to_remove]:
            del self.vocabulary[word]

    def add_word(self, original, translation):
        if not original or len(original) < 2:
            return
        original = original.strip()
        if original not in self.vocabulary:
            self.vocabulary[original] = {
                'translation': translation,
                'count': 1,
                'last_seen': datetime.now().isoformat()
            }
        else:
            self.vocabulary[original]['count'] += 1
            self.vocabulary[original]['last_seen'] = datetime.now().isoformat()
        self._prune_if_needed()
        self.save_data()

    def get_most_common(self, n=20):
        items = list(self.vocabulary.items())
        items.sort(key=lambda x: x[1]['count'], reverse=True)
        return items[:n]


vocab_manager = VocabularyManager(DATA_FILE)


# ─────────────────────────────────────────────
#  MAIN WINDOW  (odświeżony styl)
# ─────────────────────────────────────────────
class MainWindow(QMainWindow):
    start_scanner_signal = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("VN Translator")
        self.setMinimumSize(780, 620)

        # Ciemna, elegancka kolorystyka
        self.setStyleSheet("""
            QMainWindow { background: #0d0d18; }
            QLabel { color: #d4c5f0; }
            QTableWidget {
                background-color: #12121f;
                color: #d4c5f0;
                border: 1px solid #2e1e4e;
                border-radius: 10px;
                gridline-color: #1e1e35;
            }
            QHeaderView::section {
                background-color: #1a1030;
                color: #c084fc;
                padding: 10px;
                border: none;
                font-weight: bold;
                font-size: 13px;
                letter-spacing: 1px;
            }
            QTableWidget::item { padding: 6px 12px; border-bottom: 1px solid #1e1e35; }
            QTableWidget::item:selected { background: #2e1e4e; color: #f0e6ff; }
            QCheckBox { color: #d4c5f0; spacing: 8px; }
            QCheckBox::indicator {
                width: 18px; height: 18px;
                border-radius: 4px;
                border: 2px solid #7c3aed;
                background: #12121f;
            }
            QCheckBox::indicator:checked { background: #7c3aed; }
            QScrollBar:vertical {
                background: #12121f; width: 8px; border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #2e1e4e; border-radius: 4px; min-height: 20px;
            }
        """)

        w = QWidget()
        self.setCentralWidget(w)
        l = QVBoxLayout(w)
        l.setSpacing(18)
        l.setContentsMargins(32, 28, 32, 28)

        # Nagłówek z ozdobną linią
        head = QLabel("✦  VN TRANSLATOR  ✦")
        head.setAlignment(Qt.AlignCenter)
        head.setStyleSheet("""
            font-size: 24px;
            font-weight: bold;
            color: #f0e6ff;
            padding: 16px;
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #1a0a2e, stop:0.5 #200d3a, stop:1 #1a0a2e);
            border: 1px solid #4a1e7a;
            border-radius: 12px;
            letter-spacing: 4px;
        """)
        l.addWidget(head)

        self.status_label = QLabel("⏳ Inicjalizacja silnika OCR...")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("""
            font-size: 14px;
            padding: 10px;
            background: #12121f;
            border: 1px solid #2e1e4e;
            border-radius: 8px;
            color: #fbbf24;
        """)
        l.addWidget(self.status_label)

        if TTS_AVAILABLE:
            self.tts_checkbox = QCheckBox(f"  🎧  Auto-lektor przy zaznaczaniu ({TTS_TYPE.upper()})")
            self.tts_checkbox.setChecked(True)
            self.tts_checkbox.toggled.connect(self.toggle_tts)
            l.addWidget(self.tts_checkbox)

        # Toggle szerokości czcionki gry — wpływa na sklejanie tokenów
        # rozbitych przez wąskie i/l (np. "fastly" czytane jako "fast ly").
        self.narrow_font_checkbox = QCheckBox(
            "  🔤  Wąska czcionka w grze (sklejaj rozdzielone słowa, np. \"fast ly\" → \"fastly\")"
        )
        self.narrow_font_checkbox.setChecked(False)
        self.narrow_font_checkbox.toggled.connect(self.toggle_narrow_font)
        l.addWidget(self.narrow_font_checkbox)

        self.btn_start = QPushButton("⚡  URUCHOM TRANSLATOR")
        self.btn_start.setMinimumHeight(62)
        self.btn_start.setEnabled(False)
        self.btn_start.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #4c1d95, stop:1 #7c3aed);
                color: #f0e6ff;
                font-weight: bold;
                font-size: 16px;
                border-radius: 12px;
                letter-spacing: 2px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #5b21b6, stop:1 #8b5cf6);
            }
            QPushButton:disabled {
                background: #1e1e35;
                color: #3d3d5c;
            }
        """)
        self.btn_start.clicked.connect(self.start_overlay)
        l.addWidget(self.btn_start)

        info = QLabel(
            "X2 przeciągnij → tłumacz zaznaczenie (z audio)  ·  "
            "X1 przeciągnij → zapisz stały obszar  ·  "
            "X1 klik → tłumacz stały (bez audio)  ·  "
            "F2 → tłumacz stały (bez audio)  ·  ESC → powrót"
        )
        info.setWordWrap(True)
        info.setAlignment(Qt.AlignCenter)
        info.setStyleSheet("color: #6b5e8c; font-size: 11px; padding: 4px;")
        l.addWidget(info)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2e1e4e;")
        l.addWidget(sep)

        vocab_head = QLabel("📖  SŁOWNIK  —  najczęściej widziane")
        vocab_head.setStyleSheet("color: #c084fc; font-size: 13px; font-weight: bold; letter-spacing: 1px;")
        l.addWidget(vocab_head)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["🇬🇧  Angielski", "🇵🇱  Polski", "✦"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setStyleSheet(self.table.styleSheet() +
            "QTableWidget { alternate-background-color: #0f0f1c; }")
        l.addWidget(self.table)

        self.check_timer = QTimer()
        self.check_timer.timeout.connect(self.check_ready)
        self.check_timer.start(500)

    def toggle_tts(self, checked):
        engine.tts_enabled = checked
        if hasattr(overlay, 'tts_toggle_btn'):
            overlay.tts_toggle_btn.setChecked(checked)

    def toggle_narrow_font(self, checked):
        global narrow_font_mode
        narrow_font_mode = checked

    def check_ready(self):
        if engine.is_ready:
            self.status_label.setText("✅  Silnik gotowy — kliknij Uruchom")
            self.status_label.setStyleSheet("""
                color: #86efac; font-weight: bold; font-size: 14px;
                background: #0d1f18; border: 1px solid #166534;
                border-radius: 8px; padding: 10px;
            """)
            self.btn_start.setEnabled(True)
            self.check_timer.stop()
            self.refresh_table()

    def refresh_table(self):
        data = vocab_manager.get_most_common(20)
        self.table.setRowCount(len(data))
        for i, (k, v) in enumerate(data):
            self.table.setItem(i, 0, QTableWidgetItem(f"  {k}"))
            self.table.setItem(i, 1, QTableWidgetItem(f"  {v['translation']}"))
            count_item = QTableWidgetItem(f"  {v['count']}×")
            count_item.setForeground(QColor("#7c3aed"))
            self.table.setItem(i, 2, count_item)

    def start_overlay(self):
        self.hide()
        self.start_scanner_signal.emit()


# ─────────────────────────────────────────────
#  TRANSLATION OVERLAY  —  Visual Novel styl
#  • drag & drop do przesuwania
#  • ozdobna ramka z narożnikami
#  • dwukolorowe etykiety z separatorem
# ─────────────────────────────────────────────
class TranslationOverlay(QWidget):
    """
    Przesuwalny overlay w stylu dialogu Visual Novel.
    Lewy przycisk myszy na pasku tytułowym → przeciągnij.
    """

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.current_english_text = ""

        # Stan drag
        self._dragging = False
        self._drag_offset = QPoint()

        # Pozycja domyślna – prawy dolny róg (ustawiana po show)
        self._default_pos = None

        self.setMinimumWidth(540)
        self.setMaximumWidth(820)

        self._build_ui()

    # ── UI ────────────────────────────────────
    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSizeConstraint(QLayout.SetFixedSize)

        # Kontener
        self.container = QWidget()
        self.container.setObjectName("vn_box")
        self.container.setStyleSheet("""
            QWidget#vn_box {
                background-color: rgba(8, 5, 20, 235);
                border: 2px solid rgba(139, 92, 246, 180);
                border-radius: 16px;
            }
        """)
        cl = QVBoxLayout(self.container)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)

        # ── Pasek tytułowy (drag handle) ──────
        self.title_bar = QWidget()
        self.title_bar.setFixedHeight(36)
        self.title_bar.setStyleSheet("""
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 rgba(76,29,149,200), stop:1 rgba(109,40,217,200));
            border-top-left-radius: 14px;
            border-top-right-radius: 14px;
        """)
        self.title_bar.setCursor(Qt.OpenHandCursor)

        tb_layout = QHBoxLayout(self.title_bar)
        tb_layout.setContentsMargins(14, 0, 10, 0)
        tb_layout.setSpacing(8)

        title_icon = QLabel("✦ VN TRANSLATOR")
        title_icon.setStyleSheet(
            "color: rgba(240,230,255,180); font-size: 11px; "
            "letter-spacing: 2px; font-weight: bold; background: transparent;"
        )
        tb_layout.addWidget(title_icon)
        tb_layout.addStretch()

        # Wskaźnik stałego obszaru
        self.area_indicator = QLabel("📌 brak obszaru")
        self.area_indicator.setStyleSheet(
            "color: rgba(251,191,36,160); font-size: 10px; background: transparent;"
        )
        tb_layout.addWidget(self.area_indicator)

        # Przyciski TTS
        if TTS_AVAILABLE:
            self.tts_toggle_btn = QPushButton("🔊")
            self.tts_toggle_btn.setFixedSize(28, 24)
            self.tts_toggle_btn.setCheckable(True)
            self.tts_toggle_btn.setChecked(True)
            self.tts_toggle_btn.setStyleSheet("""
                QPushButton {
                    background: rgba(124,58,237,80);
                    border: 1px solid rgba(167,139,250,120);
                    border-radius: 6px; font-size: 12px; color: #c4b5fd;
                }
                QPushButton:checked { background: rgba(124,58,237,160); color: white; }
            """)
            self.tts_toggle_btn.clicked.connect(
                lambda: setattr(engine, 'tts_enabled', self.tts_toggle_btn.isChecked())
            )
            tb_layout.addWidget(self.tts_toggle_btn)

            self.speaker_btn = QPushButton("▶")
            self.speaker_btn.setFixedSize(28, 24)
            self.speaker_btn.setStyleSheet("""
                QPushButton {
                    background: rgba(236,72,153,60);
                    border: 1px solid rgba(244,114,182,100);
                    border-radius: 6px; font-size: 11px; color: #f9a8d4;
                }
                QPushButton:hover { background: rgba(236,72,153,120); }
            """)
            self.speaker_btn.clicked.connect(lambda: engine.speak(self.current_english_text))
            tb_layout.addWidget(self.speaker_btn)

        cl.addWidget(self.title_bar)

        # ── Separator ─────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("background: rgba(139,92,246,80); max-height:1px; border:none;")
        cl.addWidget(sep)

        # ── Angielski tekst ───────────────────
        self.english_label = QLabel()
        self.english_label.setStyleSheet("""
            QLabel {
                color: #e2d9f3;
                font-size: 19px;
                line-height: 1.5;
                padding: 18px 22px 12px 22px;
                background: transparent;
            }
        """)
        self.english_label.setWordWrap(True)
        self.english_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.english_label.setMinimumWidth(500)
        cl.addWidget(self.english_label)

        # ── Separator z etykietą ──────────────
        sep2_w = QWidget()
        sep2_w.setStyleSheet("background: transparent;")
        sep2_l = QHBoxLayout(sep2_w)
        sep2_l.setContentsMargins(22, 0, 22, 0)
        sep2_l.setSpacing(8)
        line_l = QFrame()
        line_l.setFrameShape(QFrame.HLine)
        line_l.setStyleSheet("background: rgba(167,139,250,60); max-height:1px; border:none;")
        arrow_lbl = QLabel("◆  tłumaczenie  ◆")
        arrow_lbl.setStyleSheet(
            "color: rgba(167,139,250,140); font-size: 9px; letter-spacing: 2px; "
            "background: transparent; white-space: nowrap;"
        )
        line_r = QFrame()
        line_r.setFrameShape(QFrame.HLine)
        line_r.setStyleSheet("background: rgba(167,139,250,60); max-height:1px; border:none;")
        sep2_l.addWidget(line_l, 1)
        sep2_l.addWidget(arrow_lbl)
        sep2_l.addWidget(line_r, 1)
        cl.addWidget(sep2_w)

        # ── Polski tekst ──────────────────────
        self.polish_label = QLabel()
        self.polish_label.setStyleSheet("""
            QLabel {
                color: #fde68a;
                font-size: 18px;
                font-weight: bold;
                line-height: 1.5;
                padding: 10px 22px 18px 22px;
                background: transparent;
            }
        """)
        self.polish_label.setWordWrap(True)
        self.polish_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.polish_label.setMinimumWidth(500)
        cl.addWidget(self.polish_label)

        outer.addWidget(self.container)

    # ── Drag & drop ───────────────────────────
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            # Kliknięcie tylko w pasek tytułowy uruchamia drag
            local_pos = event.position().toPoint()
            if self.title_bar.geometry().contains(local_pos):
                self._dragging = True
                self.title_bar.setCursor(Qt.ClosedHandCursor)
                self._drag_offset = event.globalPosition().toPoint() - self.pos()
                event.accept()

    def mouseMoveEvent(self, event):
        if self._dragging and event.buttons() & Qt.LeftButton:
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            self.title_bar.setCursor(Qt.OpenHandCursor)
            event.accept()

    # ── Ustawianie tekstu ─────────────────────
    def set_text(self, english, polish, speak=True):
        """
        speak=False dla skanów stałego obszaru (F2 / X1 klik) — tam audio
        nigdy nie powinno się odpalać automatycznie, tylko przy ręcznym
        zaznaczeniu (X2) albo kliknięciu przycisku ▶ w overlayu.
        """
        self.current_english_text = english
        self.english_label.setText(english)
        self.polish_label.setText(polish)

        def reposition():
            self.adjustSize()
            # Jeśli użytkownik nie przesunął — ustaw domyślnie prawy dolny róg
            screen = QApplication.primaryScreen().geometry()
            if self._default_pos is None:
                self._default_pos = QPoint(
                    screen.width() - self.width() - 40,
                    screen.height() - self.height() - 60
                )
                self.move(self._default_pos)

        QTimer.singleShot(0, reposition)

        if speak and TTS_AVAILABLE and engine.tts_enabled:
            QTimer.singleShot(300, lambda: engine.speak(english))

    def update_area_indicator(self, has_area, coords=None):
        if not hasattr(self, 'area_indicator'):
            return
        if has_area and coords:
            x1, y1, x2, y2 = coords
            self.area_indicator.setText(f"📌 {x2-x1}×{y2-y1} px")
            self.area_indicator.setStyleSheet(
                "color: rgba(134,239,172,180); font-size: 10px; background: transparent;"
            )
        else:
            self.area_indicator.setText("📌 brak obszaru")
            self.area_indicator.setStyleSheet(
                "color: rgba(251,191,36,160); font-size: 10px; background: transparent;"
            )


# ─────────────────────────────────────────────
#  SELECTION BOX
# ─────────────────────────────────────────────
class SelectionBox(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setGeometry(QApplication.primaryScreen().geometry())
        self.start = None
        self.end = None
        self.last_update = 0
        self.update_interval = 0.033
        self.mode = "translate"

    def paintEvent(self, event):
        if self.start and self.end:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            x1 = min(self.start[0], self.end[0])
            y1 = min(self.start[1], self.end[1])
            w = abs(self.end[0] - self.start[0])
            h = abs(self.end[1] - self.start[1])

            if self.mode == "define":
                painter.fillRect(QRect(x1, y1, w, h), QColor(251, 191, 36, 35))
                pen = QPen(QColor(251, 191, 36), 2, Qt.DashLine)
                painter.setPen(pen)
                painter.drawRect(QRect(x1, y1, w, h))
                painter.setPen(QPen(QColor(251, 191, 36)))
                painter.drawText(QRect(x1 + 8, y1 + 6, w, 20),
                                 Qt.AlignLeft, "📌 Stały obszar")
            else:
                painter.fillRect(QRect(x1, y1, w, h), QColor(139, 92, 246, 28))
                pen = QPen(QColor(167, 139, 250), 2)
                painter.setPen(pen)
                painter.drawRect(QRect(x1, y1, w, h))
                # Narożniki
                corner = 12
                c = QColor(196, 181, 253)
                painter.setPen(QPen(c, 3))
                for cx, cy, dx, dy in [
                    (x1, y1, 1, 1), (x1+w, y1, -1, 1),
                    (x1, y1+h, 1, -1), (x1+w, y1+h, -1, -1)
                ]:
                    painter.drawLine(cx, cy, cx + dx * corner, cy)
                    painter.drawLine(cx, cy, cx, cy + dy * corner)


# ─────────────────────────────────────────────
#  WĄTKI / LOGIKA
# ─────────────────────────────────────────────
text_queue = queue.Queue()
selection_start = None
is_selecting = False
mouse_listener = None
keyboard_listener = None
listeners_active = False

# Ustawiane przez checkbox w MainWindow — wpływa na clean_ocr_text()
narrow_font_mode = False


def worker_process(img, speak=True):
    """
    speak kontroluje czy overlay odpali TTS po pokazaniu wyniku:
      • True  — zaznaczenie ręczne (X2), zawsze z audio (o ile checkbox w oknie
                głównym / overlayu jest włączony)
      • False — skan stałego obszaru (F2 / X1 klik), audio wyłączone na sztywno
    """
    original, translated = engine.process_image(img, narrow_font=narrow_font_mode)
    if original and translated:
        vocab_manager.add_word(original, translated)
        ui_queue.put(("text", original, translated, speak))
    else:
        ui_queue.put(("text", "❌ Brak tekstu", "Spróbuj ponownie", speak))


def on_click(x, y, btn, pressed):
    global selection_start, is_selecting, listeners_active
    global fixed_scan_area, is_defining_area, define_start
    global last_selection_trigger_ts

    if not listeners_active:
        return

    if pressed:
        if btn == TRIGGER_KEY:
            selection_start = (x, y)
            is_selecting = True
            ui_queue.put(("sel_start", x, y, "translate"))

        elif btn == DEFINE_AREA_KEY:
            define_start = (x, y)
            is_defining_area = True

    else:
        if btn == TRIGGER_KEY and is_selecting:
            is_selecting = False
            x1, y1 = min(selection_start[0], x), min(selection_start[1], y)
            x2, y2 = max(selection_start[0], x), max(selection_start[1], y)
            ui_queue.put(("sel_hide",))
            if x2 - x1 > 10 and y2 - y1 > 10:
                now = perf_counter()
                # Debounce: ignorujemy nowy skan jeśli poprzedni odpalił się
                # mniej niż SELECTION_DEBOUNCE_SEC temu. Chroni przed kilkoma
                # równoległymi wątkami OCR/translate przy szybkim X2-X2-X2,
                # które inaczej mogłyby się prześcigać w aktualizacji overlayu.
                if now - last_selection_trigger_ts >= SELECTION_DEBOUNCE_SEC:
                    last_selection_trigger_ts = now
                    threading.Thread(
                        target=worker_process,
                        args=(ImageGrab.grab(bbox=(x1, y1, x2, y2)),),
                        kwargs={"speak": True},
                        daemon=True
                    ).start()
                # gdy w oknie debounce — po prostu ignorujemy to zaznaczenie,
                # zamiast kolejkować kolejny OCR na to samo/podobne miejsce
            else:
                ui_queue.put(("hide_overlay",))

        elif btn == DEFINE_AREA_KEY and is_defining_area:
            is_defining_area = False
            x1, y1 = min(define_start[0], x), min(define_start[1], y)
            x2, y2 = max(define_start[0], x), max(define_start[1], y)
            ui_queue.put(("sel_hide",))

            if x2 - x1 > 10 and y2 - y1 > 10:
                fixed_scan_area = (x1, y1, x2, y2)
                ui_queue.put(("area_saved", x1, y1, x2, y2))
            else:
                if fixed_scan_area:
                    fx1, fy1, fx2, fy2 = fixed_scan_area
                    img = ImageGrab.grab(bbox=(fx1, fy1, fx2, fy2))
                    # Stały obszar (X1 klik) — bez audio
                    threading.Thread(
                        target=worker_process,
                        args=(img,),
                        kwargs={"speak": False},
                        daemon=True
                    ).start()
                else:
                    ui_queue.put(("text", "ℹ️ Brak stałego obszaru",
                                  "Przeciągnij X1 żeby go zdefiniować", False))


def on_move(x, y):
    if is_defining_area and define_start:
        dx = abs(x - define_start[0])
        dy = abs(y - define_start[1])
        if dx > 5 or dy > 5:
            sel_box.start = define_start
            sel_box.end = (x, y)
            now = perf_counter()
            if now - sel_box.last_update >= sel_box.update_interval:
                ui_queue.put(("sel_show", "define"))
                sel_box.update()
                sel_box.last_update = now

    if is_selecting and sel_box.start:
        now = perf_counter()
        if now - sel_box.last_update >= sel_box.update_interval:
            sel_box.end = (x, y)
            sel_box.update()
            sel_box.last_update = now


def on_key(key):
    global listeners_active, fixed_scan_area

    if key == EXIT_KEY:
        listeners_active = False
        ui_queue.put(("sel_hide",))
        ui_queue.put(("stop_listeners",))

    elif key == FIXED_SCAN_KEY:
        if fixed_scan_area:
            x1, y1, x2, y2 = fixed_scan_area
            img = ImageGrab.grab(bbox=(x1, y1, x2, y2))
            # F2 — stały obszar, bez audio
            threading.Thread(
                target=worker_process,
                args=(img,),
                kwargs={"speak": False},
                daemon=True
            ).start()
        else:
            ui_queue.put(("text", "ℹ️ Brak stałego obszaru",
                          "Przeciągnij X1 żeby go zdefiniować", False))


def update_overlay_text():
    try:
        while True:
            cmd = ui_queue.get_nowait()

            if cmd[0] == "text":
                _, english, polish, speak = cmd
                overlay.set_text(english, polish, speak=speak)
                overlay.show()
                window.refresh_table()

            elif cmd[0] == "hide_overlay":
                overlay.hide()

            elif cmd[0] == "sel_start":
                _, sx, sy, mode = cmd
                sel_box.mode = mode
                sel_box.start = (sx, sy)
                sel_box.end = (sx, sy)
                sel_box.last_update = perf_counter()
                sel_box.show()

            elif cmd[0] == "sel_hide":
                sel_box.hide()

            elif cmd[0] == "sel_show":
                _, mode = cmd
                sel_box.mode = mode
                sel_box.show()

            elif cmd[0] == "area_saved":
                _, x1, y1, x2, y2 = cmd
                overlay.update_area_indicator(True, (x1, y1, x2, y2))
                print(f"📌 Stały obszar: {x1},{y1} → {x2},{y2}")

            elif cmd[0] == "stop_listeners":
                if mouse_listener:
                    mouse_listener.stop()
                if keyboard_listener:
                    keyboard_listener.stop()
                window.show()
                overlay.hide()

    except queue.Empty:
        pass


def start_listeners():
    global mouse_listener, keyboard_listener, listeners_active
    if mouse_listener:
        try:
            mouse_listener.stop()
        except:
            pass
    if keyboard_listener:
        try:
            keyboard_listener.stop()
        except:
            pass
    listeners_active = True
    mouse_listener = MouseListener(on_click=on_click, on_move=on_move)
    keyboard_listener = KeyboardListener(on_press=on_key)
    mouse_listener.start()
    keyboard_listener.start()
    print("🚀 Skaner uruchomiony!")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    threading.Thread(target=engine.initialize, daemon=True).start()
    window = MainWindow()
    overlay = TranslationOverlay()
    sel_box = SelectionBox()
    timer = QTimer()
    timer.timeout.connect(update_overlay_text)
    timer.start(100)
    window.start_scanner_signal.connect(start_listeners)
    window.show()
    sys.exit(app.exec())