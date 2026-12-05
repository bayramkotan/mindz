"""Word data for the languages added in v0.0.2 (az, de, fr, es, ru, ar, fa, zh).

Same shape as the Turkish and English data in lexicon.py:
- WORDS_MORE: living things, other nouns, verbs, pronouns, adjectives, function words
  (space-separated, lower case, every word of the presets included);
- PRESETS_MORE: example sentences for attention and the Transformer block;
- CORPUS_MORE: the bigram corpus for next word, beam search and word vectors,
  sentences separated by " . " and words by spaces (Chinese is written with spaces
  between words so that a word is one token);
- STARTS_MORE / BEAM_STARTS_MORE: first words offered in the sidebar; the first beam
  start is one where beam search finds a better sentence than greedy decoding (tested).
"""
from __future__ import annotations

WORDS_MORE = {
    "az": (
        "pişik pişiklər it itlər uşaq uşaqlar qız oğlan tələbə müəllim quş balıq kişi qadın",
        "süd südü top topu topa kitab kitabı kitaba alma almanı sümük sümüyü şəkil şəkli məktəb məktəbə dərs dərsi "
        "məlumat məlumatı məlumatdan model modeli ev evi ağac ağacı su suyu bağ bağda yemək yeməyi",
        "içdi içir yedi yeyir oxudu oxuyur gətirdi gətirir sevdi sevir gördü görür oynadı oynayır yatdı yatır "
        "qaçdı qaçır öyrəndi öyrənir yazdı yazır tapdı tapır verdi verir aldı alır idi istəyir gedir çəkir",
        "o onu ona onlar bu şu",
        "kiçik böyük qırmızı xoşbəxt qoca yeni yorğun ac gözəl sürətli ağıllı şirin",
        "çünki və amma ilə çox bir üçün də da",
    ),
    "de": (
        "katze katzen hund hunde kind kinder mädchen junge student studentin lehrer lehrerin vogel fisch mann frau",
        "milch ball buch apfel knochen bild schule lektion daten modell haus baum wasser garten essen",
        "trank trinkt aß isst frisst las liest brachte bringt liebte liebt sah sieht spielte spielt schlief schläft "
        "lief läuft lernt lernte schrieb schreibt fand findet gab gibt nahm nimmt war ist waren sind braucht will malt",
        "es er sie ihn ihm ihnen",
        "klein kleine kleinen kleiner groß große großen großer rot rote glücklich alt alte neu neue neues neuen "
        "müde hungrig schön schnell klug",
        "der die das den dem des ein eine einen einem weil und aber mit sehr von zu in auf für aus an bei",
    ),
    "fr": (
        "chat chats chien chiens enfant enfants fille garçon étudiant étudiante professeur oiseau poisson homme femme",
        "lait ballon balle livre pomme os image dessin école leçon données modèle maison arbre eau jardin nourriture",
        "a ont bu boit mangé mange lu lit apporté apporte aimé aime vu voit joué joue dormi dort couru court "
        "apprend appris écrit trouvé trouve donné donne pris prend était est étaient sont avait veut",
        "il elle ils elles lui eux",
        "petit petite grand grande gros grosse rouge heureux vieux nouveau nouvelle fatigué affamé beau rapide intelligent",
        "le la les l un une des de du parce que qu car et mais avec très à au aux en dans sur pour par",
    ),
    "es": (
        "gato gatos perro perros niño niños niña chico estudiante profesor profesora maestro pájaro pez hombre mujer",
        "leche pelota libro manzana hueso dibujo imagen escuela lección datos modelo casa árbol agua jardín comida",
        "bebió bebe comió come leyó lee trajo trae amó ama vio ve jugó juega durmió duerme corrió corre "
        "aprende aprendió escribió escribe encontró encuentra dio da tomó toma estaba está era es tenía tiene necesita quiere",
        "él ella ellos ellas lo le les",
        "pequeño pequeña grande rojo roja feliz viejo vieja nuevo nueva cansado hambriento hambrienta bonito rápido listo",
        "el la los las un una unos porque y pero con muy de del a al en para por desde",
    ),
    "ru": (
        "кошка кошки кошку собака собаки собаку ребёнок ребенок дети девочка мальчик студент учитель учительница "
        "птица рыба мужчина женщина",
        "молоко молока мяч мяча книга книгу книги яблоко кость рисунок картина школа школу урок данные данных "
        "модель дом дерево вода сад еда",
        "выпила выпил пьёт пьет съела съел ест прочитал прочитала читает принесла принёс принес приносит любила любит "
        "видела видит играла играет спала спит бежит учится научилась написал пишет нашла дала взяла была был были хочет",
        "она он оно они его её ее ему ей их",
        "маленькая маленький маленькую большой большая большую красный счастливый старый новый новую новая усталый "
        "голодна голодная голодный красивый быстрый умный",
        "потому что и но с со очень в на для от из к по а",
    ),
    "ar": (
        "القطة قطة القط قط الكلب كلب الطفل طفل الأطفال البنت الفتاة الولد الطالب طالب المعلم المعلمة الطائر السمكة "
        "الرجل المرأة",
        "الحليب حليب الكرة كرة الكتاب كتاب كتابا التفاحة تفاحة العظمة عظمة الصورة صورة المدرسة الدرس البيانات "
        "النموذج البيت الشجرة الماء الحديقة الطعام",
        "شربت شرب تشرب يشرب أكلت أكل يأكل تأكل قرأ قرأت يقرأ أحضر أحضرت يحضر أحب يحب رأى يرى لعب يلعب نام ينام "
        "ركض يركض يتعلم تعلم كتب يكتب وجد يجد أعطى يعطي أخذ يأخذ كانت كان يحتاج يريد",
        "هو هي هم لأنها لأنه",
        "الصغير الصغيرة صغير صغيرة الكبير الكبيرة كبير كبيرة الأحمر سعيد القديم جديد جديدا جديدة متعب جائعة جائع "
        "جميل سريع ذكي",
        "لأن و لكن مع جدا من في على إلى عن",
    ),
    "fa": (
        "گربه گربه‌ها سگ سگ‌ها کودک بچه بچه‌ها دختر پسر دانشجو دانش‌آموز معلم پرنده ماهی مرد زن",
        "شیر توپ کتاب سیب استخوان تصویر نقاشی مدرسه درس داده داده‌ها مدل خانه درخت آب باغ غذا",
        "نوشید می‌نوشد خورد می‌خورد خواند می‌خواند آورد می‌آورد دید می‌بیند خوابید می‌خوابد دوید می‌دود "
        "یاد می‌گیرد آمد نوشت می‌نویسد داد می‌دهد گرفت بود است هستند می‌خواهد می‌رود",
        "او آن آنها این",
        "کوچک بزرگ قرمز خوشحال پیر نو تازه خسته گرسنه زیبا سریع باهوش",
        "را چون و اما با خیلی از در به برای که یک",
    ),
    "zh": (
        "猫 狗 孩子 女孩 男孩 学生 老师 鸟 鱼 男人 女人 小猫 小狗",
        "牛奶 球 书 苹果 骨头 图画 学校 课 数据 模型 房子 树 水 花园 食物",
        "喝了 喝 吃了 吃 读了 读 带来了 带来 爱 看见了 看见 玩 睡觉 跑 学习 写 找到 给 拿 是 需要 想要",
        "它 他 她 他们 它们",
        "小 大 红 快乐 老 新 累 饿了 饿 漂亮 快 聪明",
        "因为 和 但是 跟 很 一本 一个 的 从 中 在",
    ),
}

VERB_ENDINGS = {
    "az": ("dı", "di", "du", "dü", "mış", "miş", "muş", "müş", "ır", "ir", "ur", "ür", "acaq", "əcək"),
    "fr": ("ait", "aient", "é"),
    "es": ("ó", "aba", "ía"),
    "ru": ("ла", "ал", "ил", "ет", "ит"),
    "fa": ("ید", "ند"),
}

FEATURES_MORE = {
    "az": ["isim", "canlı", "fel", "əvəzlik", "sifət", "bağlayıcı", "mövqe·c", "mövqe·s"],
    "de": ["Nomen", "belebt", "Verb", "Pronomen", "Adjektiv", "Funktion", "Pos·cos", "Pos·sin"],
    "fr": ["nom", "vivant", "verbe", "pronom", "adjectif", "fonction", "pos·cos", "pos·sin"],
    "es": ["sustantivo", "vivo", "verbo", "pronombre", "adjetivo", "función", "pos·cos", "pos·sin"],
    "ru": ["сущ.", "живое", "глагол", "местоим.", "прилаг.", "служ.", "поз·cos", "поз·sin"],
    "ar": ["اسم", "حي", "فعل", "ضمير", "صفة", "أداة", "موضع·c", "موضع·s"],
    "fa": ["اسم", "جاندار", "فعل", "ضمیر", "صفت", "حرف", "جای·c", "جای·s"],
    "zh": ["名词", "有生命", "动词", "代词", "形容词", "虚词", "位置·cos", "位置·sin"],
}
QK_MORE = {
    "az": ["kim?", "nəyi?", "aid?", "necə?", "yaxın·c", "yaxın·s"],
    "de": ["wer?", "was?", "gehört?", "wie?", "nah·c", "nah·s"],
    "fr": ["qui ?", "quoi ?", "à qui ?", "comment ?", "proche·c", "proche·s"],
    "es": ["¿quién?", "¿qué?", "¿de quién?", "¿cómo?", "cerca·c", "cerca·s"],
    "ru": ["кто?", "что?", "чей?", "какой?", "близко·c", "близко·s"],
    "ar": ["من؟", "ماذا؟", "لمن؟", "كيف؟", "قرب·c", "قرب·s"],
    "fa": ["چه کسی؟", "چه چیز؟", "مال کی؟", "چگونه؟", "نزدیک·c", "نزدیک·s"],
    "zh": ["谁？", "什么？", "属于？", "怎样？", "近·c", "近·s"],
}
V_MORE = {
    "az": ["şey", "canlı", "hərəkət", "keyfiyyət"],
    "de": ["Ding", "lebend", "Handlung", "Eigenschaft"],
    "fr": ["chose", "vivant", "action", "qualité"],
    "es": ["cosa", "vivo", "acción", "cualidad"],
    "ru": ["вещь", "живое", "действие", "качество"],
    "ar": ["شيء", "حي", "فعل", "صفة"],
    "fa": ["چیز", "جاندار", "کنش", "ویژگی"],
    "zh": ["事物", "生命", "动作", "性质"],
}

PRESETS_MORE = {
    "az": ["pişik südü içdi çünki o ac idi", "kiçik it böyük topu gətirdi", "tələbə yeni kitabı oxudu",
           "model məlumatdan öyrənir"],
    "de": ["die Katze trank die Milch, weil sie hungrig war", "der kleine Hund brachte den großen Ball",
           "der Student las ein neues Buch", "das Modell lernt aus Daten"],
    "fr": ["le chat a bu le lait car il était affamé", "le petit chien a apporté le gros ballon",
           "l'étudiant a lu un nouveau livre", "le modèle apprend des données"],
    "es": ["el gato bebió la leche porque estaba hambriento", "el perro pequeño trajo la pelota grande",
           "el estudiante leyó un libro nuevo", "el modelo aprende de los datos"],
    "ru": ["кошка выпила молоко потому что она была голодна", "маленькая собака принесла большой мяч",
           "студент прочитал новую книгу", "модель учится на данных"],
    "ar": ["القطة شربت الحليب لأنها جائعة", "الكلب الصغير أحضر الكرة الكبيرة", "الطالب قرأ كتابا جديدا",
           "النموذج يتعلم من البيانات"],
    "fa": ["گربه شیر را نوشید چون او گرسنه بود", "سگ کوچک آمد و توپ بزرگ را آورد", "دانشجو یک کتاب نو خواند",
           "مدل از داده یاد می‌گیرد"],
    "zh": ["猫 喝了 牛奶 因为 它 饿了", "小 狗 带来了 大 球", "学生 读了 一本 新 书", "模型 从 数据 中 学习"],
}

# ---------------------------------------------------------------- bigram corpora (written for mindz)
CORPUS_MORE = {
    "az": (
        "pişik süd içir . it top oynayır . pişik top oynayır . uşaq kitab oxuyur . uşaq top oynayır . "
        "qız kitab oxuyur . qız şəkil çəkir . uşaq şəkil çəkir . pişik yatır . it yatır . it sümük yeyir . "
        "pişik balıq yeyir . uşaq alma yeyir . qız alma yeyir . model məlumat istəyir . model çox məlumat istəyir . "
        "model məlumat ilə öyrənir . model çox sürətli öyrənir . məlumat çox vacibdir . uşaq çox sürətli qaçır . "
        "it çox sürətli qaçır . pişik yavaş yeriyir . günəş doğur . günəş batır . yağış yağır . qar yağır . "
        "uşaq məktəbə gedir . qız məktəbə gedir . müəllim dərs izah edir . müəllim kitab oxuyur . "
        "müəllim çox gözəl izah edir . qız çox gözəl çəkir . it top gətirir . pişik süd istəyir ."
    ),
    "de": (
        "die Katze trinkt Milch . der Hund spielt mit dem Ball . die Katze spielt mit dem Ball . das Kind liest ein Buch . "
        "das Mädchen liest ein Buch . das Mädchen malt ein Bild . das Kind malt ein Bild . die Katze schläft . "
        "der Hund schläft . der Hund frisst einen Knochen . die Katze frisst einen Fisch . das Kind isst einen Apfel . "
        "das Mädchen isst einen Apfel . das Modell braucht Daten . das Modell braucht sehr viele Daten . "
        "das Modell lernt aus Daten . das Modell lernt sehr schnell . Daten sind sehr wichtig . "
        "das Kind läuft sehr schnell . der Hund läuft sehr schnell . die Katze geht langsam . die Sonne geht auf . "
        "die Sonne geht unter . der Regen fällt . der Schnee fällt . das Kind geht zur Schule . "
        "das Mädchen geht zur Schule . der Lehrer erklärt die Lektion . der Lehrer liest ein Buch . "
        "der Lehrer erklärt sehr gut . das Mädchen malt sehr gut . der Hund bringt den Ball . die Katze will Milch ."
    ),
    "fr": (
        "le chat boit du lait . le chien joue avec le ballon . le chat joue avec le ballon . l'enfant lit un livre . "
        "la fille lit un livre . la fille dessine une image . l'enfant dessine une image . le chat dort . "
        "le chien dort . le chien mange un os . le chat mange un poisson . l'enfant mange une pomme . "
        "la fille mange une pomme . le modèle a besoin de données . le modèle a besoin de beaucoup de données . "
        "le modèle apprend des données . le modèle apprend très vite . les données sont très importantes . "
        "l'enfant court très vite . le chien court très vite . le chat marche lentement . le soleil se lève . "
        "le soleil se couche . la pluie tombe . la neige tombe . l'enfant va à l'école . la fille va à l'école . "
        "le professeur explique la leçon . le professeur lit un livre . le professeur explique très bien . "
        "la fille dessine très bien . le chien apporte le ballon . le chat veut du lait ."
    ),
    "es": (
        "el gato bebe leche . el perro juega con la pelota . el gato juega con la pelota . el niño lee un libro . "
        "la niña lee un libro . la niña hace un dibujo . el niño hace un dibujo . el gato duerme . el perro duerme . "
        "el perro come un hueso . el gato come un pescado . el niño come una manzana . la niña come una manzana . "
        "el modelo necesita datos . el modelo necesita muchos datos . el modelo aprende de los datos . "
        "el modelo aprende muy rápido . los datos son muy importantes . el niño corre muy rápido . "
        "el perro corre muy rápido . el gato camina despacio . el sol sale . el sol se pone . la lluvia cae . "
        "la nieve cae . el niño va a la escuela . la niña va a la escuela . el maestro explica la lección . "
        "el maestro lee un libro . el maestro explica muy bien . la niña dibuja muy bien . el perro trae la pelota . "
        "el gato quiere leche ."
    ),
    "ru": (
        "кошка пьёт молоко . собака играет с мячом . кошка играет с мячом . ребёнок читает книгу . "
        "девочка читает книгу . девочка рисует картину . ребёнок рисует картину . кошка спит . собака спит . "
        "собака ест кость . кошка ест рыбу . ребёнок ест яблоко . девочка ест яблоко . модели нужны данные . "
        "модели нужно много данных . модель учится на данных . модель учится очень быстро . данные очень важны . "
        "ребёнок бегает очень быстро . собака бегает очень быстро . кошка ходит медленно . солнце встаёт . "
        "солнце садится . идёт дождь . идёт снег . ребёнок идёт в школу . девочка идёт в школу . "
        "учитель объясняет урок . учитель читает книгу . учитель объясняет очень хорошо . "
        "девочка рисует очень хорошо . собака приносит мяч . кошка хочет молока ."
    ),
    "ar": (
        "القطة تشرب الحليب . الكلب يلعب بالكرة . القطة تلعب بالكرة . الطفل يقرأ كتابا . البنت تقرأ كتابا . "
        "البنت ترسم صورة . الطفل يرسم صورة . القطة تنام . الكلب ينام . الكلب يأكل عظمة . القطة تأكل سمكة . "
        "الطفل يأكل تفاحة . البنت تأكل تفاحة . النموذج يحتاج بيانات . النموذج يحتاج بيانات كثيرة . "
        "النموذج يتعلم من البيانات . النموذج يتعلم بسرعة كبيرة . البيانات مهمة جدا . الطفل يركض بسرعة كبيرة . "
        "الكلب يركض بسرعة كبيرة . القطة تمشي ببطء . الشمس تشرق . الشمس تغرب . المطر يهطل . الثلج يهطل . "
        "الطفل يذهب إلى المدرسة . البنت تذهب إلى المدرسة . المعلم يشرح الدرس . المعلم يقرأ كتابا . "
        "المعلم يشرح جيدا جدا . البنت ترسم جيدا جدا . الكلب يحضر الكرة . القطة تريد الحليب ."
    ),
    "fa": (
        "گربه شیر می‌نوشد . سگ با توپ بازی می‌کند . گربه با توپ بازی می‌کند . کودک کتاب می‌خواند . "
        "دختر کتاب می‌خواند . دختر نقاشی می‌کشد . کودک نقاشی می‌کشد . گربه می‌خوابد . سگ می‌خوابد . "
        "سگ استخوان می‌خورد . گربه ماهی می‌خورد . کودک سیب می‌خورد . دختر سیب می‌خورد . مدل داده می‌خواهد . "
        "مدل داده خیلی زیاد می‌خواهد . مدل از داده یاد می‌گیرد . مدل خیلی سریع یاد می‌گیرد . داده خیلی مهم است . "
        "کودک خیلی سریع می‌دود . سگ خیلی سریع می‌دود . گربه آهسته راه می‌رود . خورشید طلوع می‌کند . "
        "خورشید غروب می‌کند . باران می‌بارد . برف می‌بارد . کودک به مدرسه می‌رود . دختر به مدرسه می‌رود . "
        "معلم درس را توضیح می‌دهد . معلم کتاب می‌خواند . معلم خیلی خوب توضیح می‌دهد . "
        "دختر خیلی خوب نقاشی می‌کشد . سگ توپ را می‌آورد . گربه شیر می‌خواهد ."
    ),
    "zh": (
        "猫 喝 牛奶 . 狗 玩 球 . 猫 玩 球 . 孩子 读 书 . 女孩 读 书 . 女孩 画 图画 . 孩子 画 图画 . 猫 睡觉 . "
        "狗 睡觉 . 狗 吃 骨头 . 猫 吃 鱼 . 孩子 吃 苹果 . 女孩 吃 苹果 . 模型 需要 数据 . 模型 需要 很多 数据 . "
        "模型 从 数据 中 学习 . 模型 学习 得 很 快 . 数据 很 重要 . 孩子 跑 得 很 快 . 狗 跑 得 很 快 . "
        "猫 走 得 很 慢 . 太阳 升起 . 太阳 落下 . 雨 落下 . 雪 落下 . 孩子 去 学校 . 女孩 去 学校 . "
        "老师 讲 课 . 老师 读 书 . 老师 讲 得 很 好 . 女孩 画 得 很 好 . 狗 带来 球 . 猫 想要 牛奶 ."
    ),
}

STARTS_MORE = {
    "az": ["pişik", "it", "uşaq", "qız", "model", "müəllim", "günəş", "məlumat"],
    "de": ["die", "der", "das", "Daten"],
    "fr": ["le", "la", "l'enfant", "les"],
    "es": ["el", "la", "los"],
    "ru": ["кошка", "собака", "ребёнок", "девочка", "модель", "учитель", "солнце", "данные"],
    "ar": ["القطة", "الكلب", "الطفل", "البنت", "النموذج", "المعلم", "الشمس", "البيانات"],
    "fa": ["گربه", "سگ", "کودک", "دختر", "مدل", "معلم", "خورشید", "داده"],
    "zh": ["猫", "狗", "孩子", "女孩", "模型", "老师", "太阳", "数据"],
}
BEAM_STARTS_MORE = {
    "az": ["qız", "pişik", "uşaq", "it", "model", "müəllim"],
    "de": ["Lehrer", "Kind", "Hund", "Modell", "Mädchen", "Katze"],
    "fr": ["professeur", "l'enfant", "chien", "modèle", "fille", "chat"],
    "es": ["maestro", "niño", "perro", "modelo", "niña", "gato"],
    "ru": ["учитель", "ребёнок", "собака", "модель", "девочка", "кошка"],
    "ar": ["المعلم", "الطفل", "الكلب", "النموذج", "البنت", "القطة"],
    "fa": ["معلم", "کودک", "سگ", "مدل", "دختر", "گربه"],
    "zh": ["老师", "孩子", "狗", "模型", "女孩", "猫"],
}

# word-vector lesson: frequent little words left out of the co-occurrence counts
STOP_MORE = {
    "az": "ilə çox bir",
    "de": "der die das den dem ein einen eine mit sehr viele aus zur",
    "fr": "le la les un une du de des avec très beaucoup à se",
    "es": "el la los las un una con muy muchos de a se",
    "ru": "с в на очень много",
    "ar": "من إلى جدا",
    "fa": "را با خیلی از به است",
    "zh": "很 得 从 中 很多",
}

# BPE lesson: default text and two more examples per language
TOKEN_TEXTS = {
    "az": ["evlər evlərdə evdə ev kitablar kitablarda kitab məktəblər məktəblərdə məktəb",
           "süni intellekt süni neyron şəbəkələri öyrənmə öyrənən öyrənci",
           "gəlirəm gəlirsən gəlir gedirəm gedirsən gedir"],
    "de": ["spielen spielte spielt gespielt lernen lernte lernt gelernt machen machte macht gemacht",
           "Haus Häuser Haustür Haustüren Hausaufgabe Hausaufgaben",
           "unglücklich unfreundlich unfair glücklich freundlich fair Glück Freundlichkeit"],
    "fr": ["manger mangeons mangez mangent parler parlons parlez parlent chanter chantons chantez chantent",
           "apprendre apprenant apprentissage enseigner enseignant enseignement",
           "heureux malheureux juste injuste heureusement malheureusement"],
    "es": ["hablar hablamos hablaban comer comemos comían vivir vivimos vivían cantar cantamos cantaban",
           "aprender aprendiz aprendizaje enseñar enseñante enseñanza",
           "feliz infeliz justo injusto felizmente injustamente"],
    "ru": ["читать читаю читаешь читает писать пишу пишешь пишет играть играю играешь играет",
           "учить учитель ученик учёба учебник учительница",
           "дом дома домой домик домашний домашние"],
    "ar": ["كتب كاتب مكتوب كتاب مكتبة كتابة درس دارس مدرسة دروس علم عالم معلم",
           "يكتب نكتب تكتب يقرأ نقرأ تقرأ يلعب نلعب تلعب",
           "الكتاب الكتب المكتبة المدرسة المدارس المعلم المعلمون"],
    "fa": ["کتاب کتاب‌ها کتابخانه دانش دانشجو دانشگاه کار کارگر کارخانه خانه خانه‌ها",
           "می‌روم می‌روی می‌رود می‌خوانم می‌خوانی می‌خواند",
           "خوب خوبی خوب‌تر بد بدی بدتر"],
    "zh": ["人工 智能 人工 神经 网络 机器 学习 深度 学习 学习 机器 学生",
           "学生 学校 学习 老师 老人 老家",
           "中国 中文 中学 大学 大人 大家"],
}
