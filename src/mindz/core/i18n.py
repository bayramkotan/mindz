"""Interface strings and the per-step narration. Turkish and English live here (and in
i18n_more.py); the other languages are JSON files in core/locales/<code>.json with the
keys "ui", "phases" and "concepts" (concept titles). Anything missing falls back to English."""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

# code → (native name, right-to-left?)
LANGS = {"tr": ("Türkçe", False), "en": ("English", False), "az": ("Azərbaycanca", False), "de": ("Deutsch", False),
         "fr": ("Français", False), "es": ("Español", False), "ru": ("Русский", False), "ar": ("العربية", True),
         "fa": ("فارسی", True), "zh": ("中文", False)}


@lru_cache(maxsize=None)
def locale(code: str) -> dict:
    try:
        text = resources.files("mindz.core").joinpath("locales").joinpath(f"{code}.json").read_text(encoding="utf-8")
        return json.loads(text)
    except (FileNotFoundError, OSError, ValueError):
        return {}


def lang_name(code: str) -> str:
    return LANGS.get(code, (code, False))[0]


def is_rtl(code: str) -> bool:
    return LANGS.get(code, ("", False))[1]


class _Blank(dict):
    def __missing__(self, key):
        return ""


UI = {
    "tr": {
        "app_tagline": "Yapay zekâ, adım adım",
        "ch_ml": "MAKİNE ÖĞRENMESİ", "ch_dl": "DERİN ÖĞRENME", "ch_nlp": "DOĞAL DİL İŞLEME",
        "ch_transformer": "TRANSFORMER · LLM",
        "linreg": "Doğrusal regresyon", "linreg_sub": "Gradyan inişiyle öğrenme",
        "kmeans": "K-ortalamalar", "kmeans_sub": "Etiketsiz veriyi kümeleme",
        "mlp": "Sinir ağı", "mlp_sub": "Gizli katman sınır çiziyor",
        "tokens": "Tokenizasyon", "tokens_sub": "BPE · metni parçalara ayırma",
        "attention": "Self-attention", "attention_sub": "Kelimeler birbirine bakıyor",
        "sampling": "Sonraki kelime", "sampling_sub": "Sıcaklık · top-k · örnekleme",
        "params": "AYARLAR",
        "p_lr": "Öğrenme oranı η", "p_steps": "Adım sayısı", "p_noise": "Gürültü", "p_seed": "Tohum",
        "p_k": "Küme sayısı k", "p_blobs": "Gerçek grup sayısı", "p_dataset": "Veri", "p_hidden": "Gizli nöron",
        "p_text": "Metin", "p_merges": "Birleştirme sayısı", "p_sentence": "Cümle", "p_causal": "Nedensel maske (GPT gibi)",
        "p_start": "Başlangıç kelimesi", "p_temperature": "Sıcaklık T", "p_top_k": "Top-k", "p_length": "Uzunluk",
        "topk_off": "kapalı",
        "ds_xor": "XOR · dört köşe", "ds_circle": "Daire", "ds_moons": "İki hilal", "ds_spiral": "Sarmal",
        "text_hint": "Kendi metnini yaz, Enter'a bas",
        "sentence_hint": "Kendi cümleni yaz, Enter'a bas",
        "presets": "Hazır örnekler",
        "apply": "Uygula",
        "concepts": "KAVRAMLAR",
        "now": "ŞU AN", "formula": "İŞLEM", "explain": "AÇIKLAMA",
        "level_simple": "Basit", "level_detail": "Detaylı", "level_math": "Matematik",
        "tab_explain": "Açıklama", "tab_lesson": "Ders",
        "related": "İlgili kavramlar", "more": "Daha fazlası →", "follow": "Adımı takip et",
        "click_hint": "Şemadaki her şeye tıklayabilirsin",
        "step": "Adım", "speed": "Hız",
        "lesson_go": "Şemada göster", "next": "İleri", "prev": "Geri", "quiz": "SORU", "check": "Kontrol et",
        "right": "Doğru!", "try_again": "Tekrar dene",
        "menu_file": "&Dosya", "menu_view": "&Görünüm", "menu_play": "&Oynatma", "menu_topic": "&Konu",
        "menu_learn": "Ö&ğren", "menu_help": "&Yardım",
        "settings": "Ayarlar…", "quit": "Çıkış", "theme": "Tema", "language": "Dil",
        "show_left": "Sol paneli göster", "show_right": "Sağ paneli göster",
        "play_pause": "Oynat / Duraklat", "step_fwd": "Bir adım ileri", "step_back": "Bir adım geri",
        "to_start": "Başa dön", "to_end": "Sona git", "faster": "Hızlandır", "slower": "Yavaşlat", "loop": "Döngü",
        "lesson": "Bu konunun dersi", "reset_params": "Ayarları sıfırla",
        "shortcuts": "Klavye kısayolları", "check_updates": "Güncellemeleri denetle…", "about": "mindz hakkında",
        "theme_mint": "Nane", "theme_night": "Gece", "theme_paper": "Kâğıt", "theme_dusk": "Alacakaranlık",
        "theme_fjord": "Fiyort", "theme_oled": "Zifiri", "theme_sepia": "Sepya", "theme_forest": "Orman",
        "theme_contrast": "Yüksek kontrast",
        "appearance": "Görünüm", "playback": "Oynatma", "ui_font": "Arayüz yazı tipi",
        "mono_font": "Sayı ve formül yazı tipi", "ui_scale": "Arayüz boyutu", "diagram_scale": "Şemadaki yazı boyutu",
        "default_speed": "Varsayılan hız", "reset_defaults": "Varsayılanlara dön", "close": "Kapat",
        "shortcuts_text": "Boşluk — oynat / duraklat\n← / → — bir adım geri / ileri\nHome / End — başa / sona\n"
                          "+ / − — hızlandır / yavaşlat\nL — döngü\n1 … 9 — ilk dokuz konu\nF1 / F2 / F3 — Basit / Detaylı / Matematik\n"
                          "Ctrl+B / Ctrl+E — sol / sağ panel\nCtrl+L — ders\nCtrl+, — ayarlar\nCtrl+Q — çıkış",
        "about_text": "<b>mindz {v}</b><br><br>Yapay zekâyı düşünürken izleyerek öğren: makine öğrenmesi, sinir ağları, "
                      "tokenizasyon, attention ve dil modelleri; gerçek hesaplar, adım adım.<br><br>"
                      "© 2026 Bayram Kotan · MIT lisansı<br>"
                      "<a href='https://github.com/bayramkotan/mindz'>github.com/bayramkotan/mindz</a>",
        "upd_checking": "Güncellemeler denetleniyor…", "upd_fail": "Denetlenemedi: {err}",
        "upd_new": "Yeni sürüm var: {new} (kurulu: {cur}).<br><br>Güncellemek için: <code>pip install -U mindz</code>",
        "upd_latest": "En güncel sürümü kullanıyorsun ({v}).",
        "guessed": "tahmin", "loss": "kayıp", "accuracy": "doğruluk", "epoch": "dönem", "iteration": "yineleme",
        "class0": "sınıf 0", "class1": "sınıf 1", "vocab": "SÖZLÜK", "pairs": "EN SIK ÇİFTLER", "words": "KELİMELER",
        "text_so_far": "ÜRETİLEN METİN", "others": "diğer", "cum": "birikimli olasılık", "gd_path": "gradyan inişinin yolu",
        "best": "en iyi", "loss_surface": "KAYIP YÜZEYİ  L(w, b)", "data_line": "VERİ VE DOĞRU", "loss_curve": "KAYIP",
        "network": "AĞ", "region": "KARAR BÖLGESİ", "embedding": "GÖMME X", "matrix_q": "Q", "matrix_k": "K",
        "matrix_v": "V", "scores": "SKORLAR", "weights_a": "ATTENTION AĞIRLIKLARI", "output_o": "ÇIKTI O",
        "tokens_n": "token", "chars_n": "karakter", "diverged": "ıraksadı",
    },
    "en": {
        "app_tagline": "AI, step by step",
        "ch_ml": "MACHINE LEARNING", "ch_dl": "DEEP LEARNING", "ch_nlp": "LANGUAGE (NLP)",
        "ch_transformer": "TRANSFORMER · LLM",
        "linreg": "Linear regression", "linreg_sub": "Learning by gradient descent",
        "kmeans": "K-means", "kmeans_sub": "Grouping unlabeled data",
        "mlp": "Neural network", "mlp_sub": "A hidden layer draws a boundary",
        "tokens": "Tokenization", "tokens_sub": "BPE · cutting text into pieces",
        "attention": "Self-attention", "attention_sub": "Words look at each other",
        "sampling": "Next word", "sampling_sub": "Temperature · top-k · sampling",
        "params": "SETTINGS",
        "p_lr": "Learning rate η", "p_steps": "Steps", "p_noise": "Noise", "p_seed": "Seed",
        "p_k": "Clusters k", "p_blobs": "True groups", "p_dataset": "Data", "p_hidden": "Hidden neurons",
        "p_text": "Text", "p_merges": "Merges", "p_sentence": "Sentence", "p_causal": "Causal mask (like GPT)",
        "p_start": "First word", "p_temperature": "Temperature T", "p_top_k": "Top-k", "p_length": "Length",
        "topk_off": "off",
        "ds_xor": "XOR · four corners", "ds_circle": "Circle", "ds_moons": "Two moons", "ds_spiral": "Spiral",
        "text_hint": "Type your own text, press Enter",
        "sentence_hint": "Type your own sentence, press Enter",
        "presets": "Examples",
        "apply": "Apply",
        "concepts": "CONCEPTS",
        "now": "NOW", "formula": "OPERATION", "explain": "EXPLANATION",
        "level_simple": "Simple", "level_detail": "Detailed", "level_math": "Math",
        "tab_explain": "Explanation", "tab_lesson": "Lesson",
        "related": "Related concepts", "more": "More →", "follow": "Follow the step",
        "click_hint": "Click anything in the diagram",
        "step": "Step", "speed": "Speed",
        "lesson_go": "Show in diagram", "next": "Next", "prev": "Back", "quiz": "QUESTION", "check": "Check",
        "right": "Right!", "try_again": "Try again",
        "menu_file": "&File", "menu_view": "&View", "menu_play": "&Playback", "menu_topic": "&Topic",
        "menu_learn": "&Learn", "menu_help": "&Help",
        "settings": "Settings…", "quit": "Quit", "theme": "Theme", "language": "Language",
        "show_left": "Show left panel", "show_right": "Show right panel",
        "play_pause": "Play / Pause", "step_fwd": "Step forward", "step_back": "Step back",
        "to_start": "Go to start", "to_end": "Go to end", "faster": "Faster", "slower": "Slower", "loop": "Loop",
        "lesson": "Lesson for this topic", "reset_params": "Reset settings",
        "shortcuts": "Keyboard shortcuts", "check_updates": "Check for updates…", "about": "About mindz",
        "theme_mint": "Mint", "theme_night": "Night", "theme_paper": "Paper", "theme_dusk": "Dusk",
        "theme_fjord": "Fjord", "theme_oled": "OLED black", "theme_sepia": "Sepia", "theme_forest": "Forest",
        "theme_contrast": "High contrast",
        "appearance": "Appearance", "playback": "Playback", "ui_font": "Interface font",
        "mono_font": "Number and formula font", "ui_scale": "Interface size", "diagram_scale": "Diagram text size",
        "default_speed": "Default speed", "reset_defaults": "Back to defaults", "close": "Close",
        "shortcuts_text": "Space — play / pause\n← / → — step back / forward\nHome / End — start / end\n"
                          "+ / − — faster / slower\nL — loop\n1 … 9 — the first nine topics\nF1 / F2 / F3 — Simple / Detailed / Math\n"
                          "Ctrl+B / Ctrl+E — left / right panel\nCtrl+L — lesson\nCtrl+, — settings\nCtrl+Q — quit",
        "about_text": "<b>mindz {v}</b><br><br>Learn AI by watching it think: machine learning, neural networks, "
                      "tokenization, attention and language models, with real arithmetic, step by step.<br><br>"
                      "© 2026 Bayram Kotan · MIT licence<br>"
                      "<a href='https://github.com/bayramkotan/mindz'>github.com/bayramkotan/mindz</a>",
        "upd_checking": "Checking for updates…", "upd_fail": "Could not check: {err}",
        "upd_new": "A new version is available: {new} (installed: {cur}).<br><br>To update: <code>pip install -U mindz</code>",
        "upd_latest": "You have the latest version ({v}).",
        "guessed": "guess", "loss": "loss", "accuracy": "accuracy", "epoch": "epoch", "iteration": "iteration",
        "class0": "class 0", "class1": "class 1", "vocab": "VOCABULARY", "pairs": "MOST FREQUENT PAIRS", "words": "WORDS",
        "text_so_far": "GENERATED TEXT", "others": "others", "cum": "cumulative probability", "gd_path": "path of gradient descent",
        "best": "best", "loss_surface": "LOSS SURFACE  L(w, b)", "data_line": "DATA AND LINE", "loss_curve": "LOSS",
        "network": "NETWORK", "region": "DECISION REGION", "embedding": "EMBEDDING X", "matrix_q": "Q", "matrix_k": "K",
        "matrix_v": "V", "scores": "SCORES", "weights_a": "ATTENTION WEIGHTS", "output_o": "OUTPUT O",
        "tokens_n": "tokens", "chars_n": "characters", "diverged": "diverged",
    },
}

# phase → (title, what is happening now). {name} fields come from the frame's extra data.
PHASES = {
    "tr": {
        "lr_data": ("Veri", "Elimizde {n} nokta var: her biri bir x ve ona karşılık gelen bir y. Amaç, bu noktalara en iyi uyan <b>doğruyu</b> bulmak; böylece yeni bir x için y'yi tahmin edebiliriz."),
        "lr_init": ("Rastgele bir başlangıç", "Model bir doğru: ŷ = w·x + b. Öğrenilecek iki sayı var, eğim <b>w</b> ve kesişim <b>b</b>. Bilerek kötü bir yerden başlıyoruz: w = {w}, b = {b}."),
        "lr_predict": ("Tahmin", "Model her nokta için bir tahmin üretiyor: ŷ = w·x + b. Tahminler şu anki doğrunun üzerinde duruyor."),
        "lr_error": ("Hata", "Her noktada tahmin ile gerçek değer arasındaki fark: <b>e = ŷ − y</b>. Dikey çizgiler bu hataları gösteriyor; uzun çizgi büyük hata demek."),
        "lr_loss": ("Kayıp (MSE)", "Bütün hataların karelerinin ortalaması tek bir sayıya iniyor: <b>L = {loss}</b>. Kare almak hem eksi işaretten kurtarır hem büyük hataları daha çok cezalandırır. Öğrenmenin hedefi bu sayıyı küçültmek."),
        "lr_grad": ("Gradyan", "Kayıp, w ve b biraz değişince ne kadar değişir? <b>∂L/∂w = {dw}</b>, <b>∂L/∂b = {db}</b>. Gradyan yokuş yukarıyı gösterir; sağdaki kayıp yüzeyinde ok olarak görünüyor."),
        "lr_update": ("Güncelleme", "Gradyanın <b>tersine</b> küçük bir adım atılıyor: w ← w − η·∂L/∂w. η = {lr} adımın boyunu belirler. Yeni değerler: w = {w}, b = {b}. Doğru biraz döndü ve kaydı."),
        "lr_step": ("{k}. adım", "Aynı döngü tekrar ediyor: tahmin, hata, gradyan, güncelleme. Kayıp şimdi <b>{loss}</b>; w = {w}, b = {b}. Sağda yol, kaybın en düşük olduğu noktaya doğru iniyor."),
        "lr_diverged": ("Iraksadı!", "η = {lr} çok büyük: her adım vadinin dibini aşıp karşı yamaçta daha yükseğe çıkıyor ve kayıp patlıyor. Öğrenme oranını küçült ve tekrar dene."),
        "lr_done": ("Sonuç", "Gradyan inişi w = {w}, b = {b} buldu. Matematikle doğrudan hesaplanan en iyi çözüm w = {wo}, b = {bo}. Yeterince adımla gradyan inişi aynı yere varır; büyük modellerde formül olmadığı için tek yol budur."),
        "km_data": ("Etiketsiz veri", "{n} nokta var ama hiçbirinin etiketi yok; kimse bize hangi grubun hangisi olduğunu söylemedi. K-ortalamalar bu noktaları kendi kendine <b>k = {k}</b> gruba ayıracak."),
        "km_init": ("Başlangıç merkezleri", "Rastgele {k} nokta seçilip küme merkezi (μ) yapıldı. Kötü bir seçim daha uzun sürmeye ya da kötü bir sonuca yol açabilir; tohumu değiştirerek dene."),
        "km_assign": ("{it}. tur · atama", "Her nokta kendisine <b>en yakın</b> merkezin rengini alıyor. Bu turda {changed} nokta grup değiştirdi."),
        "km_update": ("{it}. tur · merkezleri taşı", "Her merkez, kendi grubundaki noktaların <b>ortalamasına</b> taşınıyor. Toplam uzaklık karesi J = {J}."),
        "km_done": ("Yakınsadı", "{it}. turda hiçbir nokta grup değiştirmedi; artık merkezler de kımıldamaz. Algoritma durdu. Son J = {J}."),
        "nn_data": ("İki sınıf", "{n} nokta, iki renk: her noktanın sınıfı 0 ya da 1. Bu iki sınıfı <b>tek bir doğruyla</b> ayırmak mümkün değil; işte bu yüzden gizli katmanlı bir sinir ağına ihtiyaç var."),
        "nn_init": ("Rastgele ağırlıklar", "Ağın {h} gizli nöronu var. Bütün ağırlıklar rastgele; sağdaki renkli bölge ağın şu an verdiği cevap ve henüz hiçbir anlamı yok."),
        "nn_input": ("Bir örnek: girdi", "Ağın içini görmek için tek bir noktayı takip edelim: x = ({x1}, {x2}), doğru cevap y = {yv}."),
        "nn_hidden": ("Gizli katman: ağırlıklı toplam", "Her gizli nöron iki girdiyi kendi ağırlıklarıyla çarpıp topluyor ve bias ekliyor: z = W₁·x + b₁. Kalın çizgiler büyük ağırlıklar; turuncu pozitif, mavi negatif."),
        "nn_act": ("Aktivasyon: tanh", "Her z, tanh'tan geçip −1 ile 1 arasına sıkıştırılıyor. Bu <b>doğrusal olmayan</b> adım olmasaydı, kaç katman koyarsak koyalım ağ yine tek bir doğru çizebilirdi."),
        "nn_out": ("Çıktı nöronu", "Gizli nöronların çıktıları tekrar ağırlıklandırılıp toplanıyor ve sigmoid ile 0–1 arası bir olasılığa çevriliyor: ŷ = {o}. 0,5'ten büyükse ağ \"sınıf 1\" diyor."),
        "nn_loss": ("Kayıp: çapraz entropi", "Bütün noktalar için cevapların ne kadar yanlış olduğu tek bir sayıda: L = {loss}. Doğru sınıfa düşük olasılık vermek çok pahalıya patlar."),
        "nn_backward": ("Geri yayılım", "Hata, çıktıdan girdiye doğru <b>geriye</b> akıyor. Zincir kuralı her ağırlığın kayba ne kadar katkı yaptığını hesaplıyor; mor parıltı gradyanın aktığı yolu gösteriyor."),
        "nn_update": ("Bir öğrenme adımı", "Her ağırlık kendi gradyanının tersine küçük bir adım attı (η = {lr}). Sağdaki bölge biraz değişti. Şimdi bu döngüyü yüzlerce kez tekrar edeceğiz."),
        "nn_epoch": ("{ep}. dönem", "Ağ bütün veriyi {ep} kez gördü. Kayıp <b>{loss}</b>, doğruluk <b>%{acc}</b>. Sınır, sınıfları ayıracak şekle doğru eğiliyor."),
        "nn_done": ("Öğrendi", "Son doğruluk %{acc}. İnce çizgiler {h} gizli nöronun her birinin çizdiği doğru; çıktı nöronu bu doğruları birleştirerek eğri bir sınır elde ediyor. Derin öğrenmenin özü bu: basit parçalardan karmaşık şekiller."),
        "tk_text": ("Ham metin", "Metinde {n} kelime var. Bir dil modeli harfleri ya da kelimeleri doğrudan göremez; önce metni <b>token</b> denen parçalara ayırıp her birine bir numara vermek gerekir."),
        "tk_split": ("Harflere böl", "Her kelime tek tek karakterlere bölündü; ▁ işareti kelimenin başını gösteriyor. Başlangıç sözlüğü yalnızca bu karakterlerden oluşuyor: {nv} token."),
        "tk_count": ("{m}. birleştirme · çiftleri say", "Yan yana duran her token çiftinin metinde kaç kez geçtiği sayılıyor. En sık çift kazanır: <b>{a}{b}</b> ({bc} kez)."),
        "tk_merge": ("{m}. birleştirme · {ab}", "<b>{a}</b> + <b>{b}</b> → <b>{ab}</b>. Bu çift her yerde tek bir token oldu ve sözlüğe yeni bir kelime parçası eklendi. Sık geçen ekler ve kökler böyle ortaya çıkar."),
        "tk_done": ("Token numaraları", "Sonuç: {chars} karakter yerine {ntok} token. Model metni artık bu numaraların dizisi olarak görüyor. Gerçek modellerin sözlüğünde 30 000 ile 200 000 arası token bulunur."),
        "at_embed": ("Gömme (embedding)", "{n} kelimenin her biri bir sayı vektörü oldu. Burada her boyutun bir anlamı var (isim mi, canlı mı, fiil mi…), son iki boyut da kelimenin <b>konumunu</b> taşıyor."),
        "at_q": ("Sorgu (Q)", "Her kelime W_Q ile çarpılıp bir <b>soru</b> vektörü oluyor: \"Ben neyi arıyorum?\" Bir zamir canlı bir şey arar, bir sıfat ait olduğu ismi."),
        "at_k": ("Anahtar (K)", "Her kelime W_K ile bir <b>etiket</b> vektörü üretiyor: \"Ben neyim?\" Sorular bu etiketlerle karşılaştırılacak."),
        "at_v": ("Değer (V)", "Her kelime W_V ile bir <b>içerik</b> vektörü üretiyor: biri ona dikkat ederse aktaracağı bilgi."),
        "at_score": ("\"{w}\" için skorlar", "\"{w}\" kelimesinin sorusu, bütün kelimelerin anahtarlarıyla nokta çarpımına giriyor. Yüksek skor \"tam aradığım şey\" demek."),
        "at_softmax": ("\"{w}\" · softmax", "Skorlar softmax ile toplamı 1 olan ağırlıklara dönüştü. \"{w}\" en çok <b>\"{top}\"</b> kelimesine bakıyor (%{p})."),
        "at_mix": ("\"{w}\" · yeni anlam", "\"{w}\" için çıktı, bütün değer vektörlerinin ağırlıklı toplamı. Kelime artık baktığı kelimelerin bilgisini de taşıyor; \"{top}\" kelimesinin bilgisi en baskın olanı."),
        "at_done": ("Attention haritası", "Her satır bir kelimenin nereye baktığını gösteriyor. Bir Transformer bu işlemi onlarca kafa ve katmanda tekrarlar; dil modellerinin bağlamı anlaması bu sayede olur."),
        "sp_start": ("Bir dil modeli", "Bu küçük model, örnek metinde hangi kelimenin hangisinden sonra geldiğini saydı ({nv} kelime). Şimdi \"{w}\" ile başlayıp kelime kelime metin üretecek."),
        "sp_logits": ("{n}. kelime · logit", "\"{prev}\" kelimesinden sonra gelebilecek her kelime için bir puan (logit) var. Büyük modeller bu puanları milyarlarca parametreyle hesaplar; bizimki sayarak."),
        "sp_temp": ("Sıcaklık T = {T}", "Logitler T'ye bölünüyor. T küçükse farklar büyür ve model emin konuşur; T büyükse farklar erir ve şaşırtıcı kelimeler şans bulur."),
        "sp_softmax": ("Olasılıklar", "Softmax puanları olasılığa çevirdi. En olası kelime \"{top}\" (%{pp}); listede görünmeyen bütün kelimelerin toplamı %{rest}."),
        "sp_topk": ("Top-{k}", "Yalnızca en olası {k} kelime bırakılıp olasılıklar yeniden ölçeklendi. Böylece saçma kelimelerin seçilme ihtimali sıfırlanıyor."),
        "sp_sample": ("Zar atılıyor", "0 ile 1 arasında rastgele bir sayı çekildi: u = {u}. Birikimli olasılık çubuğunda u'nun düştüğü yer seçilen kelime: <b>\"{w}\"</b> (%{pw})."),
        "sp_append": ("Metne ekle", "\"{w}\" metne eklendi. Bir sonraki adımda model bu yeni metne bakarak devam edecek: dil modelleri her seferinde <b>bir token</b> üretir."),
        "sp_done": ("Üretilen metin", "T = {T} ile üretilen metin. Aynı başlangıçla sıcaklığı ya da tohumu değiştirip farklı metinler dene."),
    },
    "en": {
        "lr_data": ("Data", "We have {n} points, each an x with its y. The goal is the <b>straight line</b> that fits them best, so that we can predict y for a new x."),
        "lr_init": ("A random start", "The model is a line: ŷ = w·x + b. Two numbers have to be learnt, the slope <b>w</b> and the intercept <b>b</b>. We deliberately start badly: w = {w}, b = {b}."),
        "lr_predict": ("Prediction", "The model makes a prediction for every point: ŷ = w·x + b. The predictions sit on the current line."),
        "lr_error": ("Error", "At every point, the gap between prediction and truth: <b>e = ŷ − y</b>. The vertical lines show these errors; a long line is a big error."),
        "lr_loss": ("Loss (MSE)", "The mean of all squared errors becomes one number: <b>L = {loss}</b>. Squaring removes the sign and punishes big errors more. Learning means making this number small."),
        "lr_grad": ("Gradient", "How much does the loss change when w and b change a little? <b>∂L/∂w = {dw}</b>, <b>∂L/∂b = {db}</b>. The gradient points uphill; it is the arrow on the loss surface on the right."),
        "lr_update": ("Update", "Take a small step <b>against</b> the gradient: w ← w − η·∂L/∂w. η = {lr} sets the step size. New values: w = {w}, b = {b}. The line turned and moved a little."),
        "lr_step": ("Step {k}", "The same loop again: predict, error, gradient, update. The loss is now <b>{loss}</b>; w = {w}, b = {b}. On the right, the path walks down towards the lowest loss."),
        "lr_diverged": ("Diverged!", "η = {lr} is too large: every step jumps over the bottom of the valley and lands higher on the other side, and the loss explodes. Make the learning rate smaller and try again."),
        "lr_done": ("Result", "Gradient descent found w = {w}, b = {b}. The best solution, computed directly by algebra, is w = {wo}, b = {bo}. With enough steps gradient descent gets there too; for big models there is no formula, so this is the only way."),
        "km_data": ("Unlabeled data", "{n} points, none of them labelled; nobody told us which group is which. K-means will split them into <b>k = {k}</b> groups on its own."),
        "km_init": ("Starting centres", "{k} random points were picked as cluster centres (μ). A poor pick can take longer or end badly; try another seed."),
        "km_assign": ("Round {it} · assign", "Every point takes the colour of its <b>nearest</b> centre. {changed} points changed group in this round."),
        "km_update": ("Round {it} · move the centres", "Every centre moves to the <b>mean</b> of the points in its group. Total squared distance J = {J}."),
        "km_done": ("Converged", "In round {it} no point changed group, so the centres will not move again. The algorithm stops. Final J = {J}."),
        "nn_data": ("Two classes", "{n} points in two colours: each point is class 0 or class 1. No <b>single straight line</b> can separate them, which is why we need a neural network with a hidden layer."),
        "nn_init": ("Random weights", "The network has {h} hidden neurons. All weights are random; the coloured region on the right is the network's current answer and means nothing yet."),
        "nn_input": ("One example: input", "To look inside, follow one point: x = ({x1}, {x2}), the right answer is y = {yv}."),
        "nn_hidden": ("Hidden layer: weighted sum", "Every hidden neuron multiplies the two inputs by its own weights, adds them and adds a bias: z = W₁·x + b₁. Thick lines are big weights; amber positive, blue negative."),
        "nn_act": ("Activation: tanh", "Every z goes through tanh and is squeezed between −1 and 1. Without this <b>non-linear</b> step the network could only ever draw one straight line, however many layers it had."),
        "nn_out": ("Output neuron", "The hidden outputs are weighted and summed again, and the sigmoid turns the sum into a probability between 0 and 1: ŷ = {o}. Above 0.5 the network says \"class 1\"."),
        "nn_loss": ("Loss: cross-entropy", "How wrong the answers are, over all points, as one number: L = {loss}. Giving the right class a low probability is very expensive."),
        "nn_backward": ("Backpropagation", "The error flows <b>backwards</b> from the output to the input. The chain rule works out how much each weight contributed to the loss; the violet glow is the path of the gradient."),
        "nn_update": ("One learning step", "Every weight took a small step against its own gradient (η = {lr}). The region on the right changed a little. Now this loop repeats hundreds of times."),
        "nn_epoch": ("Epoch {ep}", "The network has seen all the data {ep} times. Loss <b>{loss}</b>, accuracy <b>{acc}%</b>. The boundary bends towards a shape that separates the classes."),
        "nn_done": ("Learnt", "Final accuracy {acc}%. The thin lines are the straight line each of the {h} hidden neurons draws; the output neuron combines them into a curved boundary. That is the heart of deep learning: complex shapes from simple parts."),
        "tk_text": ("Raw text", "The text has {n} words. A language model cannot read letters or words directly; the text is first cut into pieces called <b>tokens</b>, and each gets a number."),
        "tk_split": ("Split into characters", "Every word is split into characters; ▁ marks the start of a word. The starting vocabulary is just these characters: {nv} tokens."),
        "tk_count": ("Merge {m} · count pairs", "Count how often every pair of neighbouring tokens occurs in the text. The most frequent pair wins: <b>{a}{b}</b> ({bc} times)."),
        "tk_merge": ("Merge {m} · {ab}", "<b>{a}</b> + <b>{b}</b> → <b>{ab}</b>. The pair became one token everywhere and a new word piece joined the vocabulary. This is how frequent endings and stems appear."),
        "tk_done": ("Token ids", "Result: {ntok} tokens instead of {chars} characters. The model now sees the text as this sequence of numbers. Real models have vocabularies of 30,000 to 200,000 tokens."),
        "at_embed": ("Embedding", "Each of the {n} words became a vector of numbers. Here every dimension has a meaning (noun? living? verb? …), and the last two carry the word's <b>position</b>."),
        "at_q": ("Query (Q)", "Each word times W_Q becomes a <b>question</b>: \"what am I looking for?\" A pronoun looks for something living, an adjective for its noun."),
        "at_k": ("Key (K)", "Each word times W_K becomes a <b>label</b>: \"what am I?\" Questions will be compared with these labels."),
        "at_v": ("Value (V)", "Each word times W_V becomes its <b>content</b>: what it passes on when someone pays attention to it."),
        "at_score": ("Scores for \"{w}\"", "The question of \"{w}\" is dotted with the key of every word. A high score means \"just what I am looking for\"."),
        "at_softmax": ("\"{w}\" · softmax", "Softmax turns the scores into weights that add up to 1. \"{w}\" looks most at <b>\"{top}\"</b> ({p}%)."),
        "at_mix": ("\"{w}\" · new meaning", "The output for \"{w}\" is the weighted sum of all value vectors. The word now carries information from the words it looked at, most of all from \"{top}\"."),
        "at_done": ("Attention map", "Every row shows where one word looks. A Transformer repeats this in dozens of heads and layers; that is how language models understand context."),
        "sp_start": ("A language model", "This tiny model counted which word follows which in a sample text ({nv} words). Now it will write, word by word, starting from \"{w}\"."),
        "sp_logits": ("Word {n} · logits", "Every word that could follow \"{prev}\" has a score (logit). Big models compute these scores with billions of parameters; ours by counting."),
        "sp_temp": ("Temperature T = {T}", "The logits are divided by T. A small T makes the differences bigger and the model sure of itself; a large T melts them and lets surprising words in."),
        "sp_softmax": ("Probabilities", "Softmax turned the scores into probabilities. The likeliest word is \"{top}\" ({pp}%); all words not in the list add up to {rest}%."),
        "sp_topk": ("Top-{k}", "Only the {k} likeliest words are kept and their probabilities rescaled, so absurd words cannot be picked any more."),
        "sp_sample": ("Rolling the dice", "A random number between 0 and 1 was drawn: u = {u}. Where u falls on the cumulative bar is the chosen word: <b>\"{w}\"</b> ({pw}%)."),
        "sp_append": ("Append", "\"{w}\" was added to the text. Next, the model continues from this new text: language models write <b>one token</b> at a time."),
        "sp_done": ("Generated text", "The text written with T = {T}. Try other temperatures or seeds with the same first word."),
    },
}


def ui(lang: str, key: str, **kw) -> str:
    text = UI[lang].get(key) if lang in UI else locale(lang).get("ui", {}).get(key)
    if text is None:
        text = UI["en"].get(key, key)
    return text.format_map(_Blank(kw)) if kw else text


def phase(lang: str, key: str, **kw) -> tuple[str, str]:
    pair = PHASES[lang].get(key) if lang in PHASES else locale(lang).get("phases", {}).get(key)
    title, body = pair if pair else PHASES["en"].get(key, (key, ""))
    fm = _Blank({k: v for k, v in kw.items() if not isinstance(v, (list, dict))})
    return title.format_map(fm), body.format_map(fm)


def _merge_more() -> None:
    from .i18n_more import PHASES_MORE, UI_MORE
    for code in ("tr", "en"):
        clash = set(UI[code]) & set(UI_MORE[code])
        if clash:
            raise ValueError(f"interface keys defined twice: {sorted(clash)}")
        UI[code].update(UI_MORE[code])
        PHASES[code].update(PHASES_MORE[code])
    from .i18n_v4 import UI_V4
    for code in ("tr", "en"):
        clash = set(UI[code]) & set(UI_V4[code])
        if clash:
            raise ValueError(f"interface keys defined twice: {sorted(clash)}")
        UI[code].update(UI_V4[code])


_merge_more()
