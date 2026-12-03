"""A guided lesson for every topic: steps tied to moments of the run, and a question."""
from __future__ import annotations

L = {
    "linreg": {
        "tr": ([
            ("Problem", "Elimizde noktalar var ve bunlara en iyi uyan doğruyu arıyoruz. Doğrunun iki ayarı var: eğim w ve kesişim b.", "lr_init"),
            ("Ne kadar kötüyüz?", "Her noktada tahminle gerçek arasındaki farkı ölç, karelerini al, ortalamasını bul. Bu tek sayı, kayıp, modelin karnesi.", "lr_loss"),
            ("Hangi yöne gitmeli?", "Gradyan, kaybın en hızlı arttığı yönü gösterir. Sağdaki haritada ok olarak görünüyor. Biz tersine gideceğiz.", "lr_grad"),
            ("Küçük bir adım", "w ve b gradyanın tersine, η kadar ölçeklenmiş bir adımla değişti. Doğru biraz daha iyi bir yere geldi.", "lr_update"),
            ("Tekrar, tekrar", "Yineledikçe sağdaki yol vadinin dibine iniyor. Şimdi soldan η = 0,3 seç: ne oluyor? Sonra η = 0,01 ile dene.", "lr_step"),
            ("Varış", "Gradyan inişinin bulduğu doğru, formülle hesaplanan en iyi doğruya çok yakın. Sinir ağlarında formül yoktur; tek yöntem budur.", "lr_done"),
        ], {"q": "Öğrenme oranı çok büyük seçilirse ne olur?",
            "options": ["Öğrenme hızlanır ve her zaman daha iyi sonuç verir", "Adımlar vadinin dibini aşar ve kayıp büyüyebilir",
                        "Hiçbir şey değişmez", "Model daha fazla parametre kazanır"], "answer": 1}),
        "en": ([
            ("The problem", "We have points and want the straight line that fits them best. The line has two knobs: slope w and intercept b.", "lr_init"),
            ("How bad are we?", "Measure the gap between prediction and truth at every point, square it, take the mean. This single number, the loss, is the model's grade.", "lr_loss"),
            ("Which way?", "The gradient points where the loss rises fastest. It is the arrow on the map on the right. We go the other way.", "lr_grad"),
            ("A small step", "w and b moved against the gradient, by a step scaled by η. The line is now in a slightly better place.", "lr_update"),
            ("Again and again", "Step after step the path on the right walks down into the valley. Now pick η = 0.3 on the left: what happens? Then try η = 0.01.", "lr_step"),
            ("Arrival", "The line gradient descent found is very close to the best line computed by formula. Neural networks have no formula; this is the only way.", "lr_done"),
        ], {"q": "What happens if the learning rate is too large?",
            "options": ["Learning gets faster and always better", "Steps overshoot the bottom of the valley and the loss can grow",
                        "Nothing changes", "The model gains more parameters"], "answer": 1}),
    },
    "kmeans": {
        "tr": ([
            ("Etiket yok", "Noktaların hiçbirinin grubunu bilmiyoruz. Bu denetimsiz öğrenme: yapıyı algoritma bulacak.", "km_data"),
            ("Rastgele merkezler", "k tane rastgele nokta merkez seçildi. Sonuç bu seçime bağlı olabilir.", "km_init"),
            ("En yakına katıl", "Her nokta en yakın merkezin rengini alıyor.", "km_assign"),
            ("Ortaya yürü", "Her merkez kendi grubunun ortalamasına taşınıyor. Sonra yine atama… Bu iki adım dönüşümlü tekrarlanır.", "km_update"),
            ("Durma", "Hiçbir nokta grup değiştirmeyince algoritma biter. Şimdi k'yı gerçek grup sayısından farklı seç ve ne olduğunu gör.", "km_done"),
        ], {"q": "K-ortalamalarda bir merkez her turda nereye taşınır?",
            "options": ["En uzak noktaya", "Rastgele bir yere", "Kendi grubundaki noktaların ortalamasına", "Diğer merkezlerin ortasına"],
            "answer": 2}),
        "en": ([
            ("No labels", "We do not know any point's group. This is unsupervised learning: the algorithm will find the structure.", "km_data"),
            ("Random centres", "k random points were chosen as centres. The result can depend on this choice.", "km_init"),
            ("Join the nearest", "Every point takes the colour of the nearest centre.", "km_assign"),
            ("Walk to the middle", "Every centre moves to the mean of its group. Then assign again… These two steps alternate.", "km_update"),
            ("Stop", "When no point changes group, the algorithm ends. Now set k different from the true number of groups and see what happens.", "km_done"),
        ], {"q": "Where does a k-means centre move in every round?",
            "options": ["To the furthest point", "Somewhere random", "To the mean of the points in its group", "To the middle of the other centres"],
            "answer": 2}),
    },
    "mlp": {
        "tr": ([
            ("Tek doğru yetmez", "Bu iki sınıfı ayıracak tek bir düz çizgi yok. Gizli katmanlı bir ağ deneyeceğiz.", "nn_data"),
            ("İleri geçiş", "Bir noktayı takip et: girdiler ağırlıklarla çarpılıp toplanıyor…", "nn_hidden"),
            ("Bükülme", "…tanh ile sıkıştırılıyor. Bu doğrusal olmayan adım, ağın eğri sınırlar çizebilmesinin sırrı.", "nn_act"),
            ("Hata geriye akar", "Kayıp hesaplandı; geri yayılım her ağırlığın suçunu buluyor.", "nn_backward"),
            ("Öğrenme", "Yüzlerce adım sonra sınır verinin şekline uydu. Kayıp eğrisine bak.", "nn_epoch"),
            ("Parçaların toplamı", "İnce çizgiler gizli nöronların doğruları. Gizli nöron sayısını 2'ye indir ve daireyi ya da sarmalı dene.", "nn_done"),
        ], {"q": "Aktivasyon fonksiyonu (tanh) olmasaydı ağ ne çizebilirdi?",
            "options": ["Daha karmaşık sınırlar", "Yalnızca tek bir düz çizgi", "Hiçbir şey; ağ çalışmazdı", "Sadece daireler"],
            "answer": 1}),
        "en": ([
            ("One line is not enough", "No single straight line separates these two classes. We will try a network with a hidden layer.", "nn_data"),
            ("Forward pass", "Follow one point: the inputs are multiplied by weights and added up…", "nn_hidden"),
            ("The bend", "…and squeezed by tanh. This non-linear step is the secret of curved boundaries.", "nn_act"),
            ("The error flows back", "The loss is computed; backpropagation finds every weight's share of the blame.", "nn_backward"),
            ("Learning", "After hundreds of steps the boundary fits the shape of the data. Look at the loss curve.", "nn_epoch"),
            ("Sum of parts", "The thin lines are the hidden neurons' lines. Set hidden neurons to 2 and try the circle or the spiral.", "nn_done"),
        ], {"q": "Without the activation function (tanh), what could the network draw?",
            "options": ["More complex boundaries", "Only a single straight line", "Nothing; it would not run", "Only circles"],
            "answer": 1}),
    },
    "tokens": {
        "tr": ([
            ("Model harf okumaz", "Bir dil modeli metni sayı dizisi olarak görür. Önce metni parçalara ayırmalıyız.", "tk_text"),
            ("Harflerden başla", "Her kelime karakterlerine bölündü. Bu hâliyle metin çok uzun bir dizi olurdu.", "tk_split"),
            ("Say ve birleştir", "En sık yan yana gelen iki parça bulunup tek parça yapılıyor.", "tk_merge"),
            ("Ekler ortaya çıkıyor", "Birkaç birleştirme sonra sık geçen kökler ve ekler token oluyor. Kendi metnini yaz ve dene.", "tk_done"),
        ], {"q": "BPE her adımda hangi iki parçayı birleştirir?",
            "options": ["Alfabetik olarak ilk iki harfi", "Metinde en sık yan yana gelen çifti", "Rastgele bir çifti", "En uzun iki kelimeyi"],
            "answer": 1}),
        "en": ([
            ("Models do not read letters", "A language model sees text as a sequence of numbers. First we must cut the text into pieces.", "tk_text"),
            ("Start from letters", "Every word is split into its characters. Like this the text would be a very long sequence.", "tk_split"),
            ("Count and merge", "The two pieces that stand together most often become one piece.", "tk_merge"),
            ("Endings appear", "After a few merges, frequent stems and endings become tokens. Type your own text and try.", "tk_done"),
        ], {"q": "Which two pieces does BPE merge at each step?",
            "options": ["The first two letters alphabetically", "The pair that stands together most often in the text", "A random pair", "The two longest words"],
            "answer": 1}),
    },
    "attention": {
        "tr": ([
            ("Kelimeler sayı oldu", "Her kelimenin bir gömme vektörü var. Son iki sayı kelimenin konumu.", "at_embed"),
            ("Soru, etiket, içerik", "Her kelimeden üç vektör: Q (ne arıyorum), K (neyim), V (ne aktarırım).", "at_v"),
            ("Kim kime uyar?", "Bir kelimenin sorusu bütün etiketlerle karşılaştırılıyor; softmax bunu yüzdeye çeviriyor.", "at_softmax"),
            ("Bağlam", "Kelime, baktığı kelimelerin bilgisini topluyor. Zamir artık kimi kastettiğini taşıyor.", "at_mix"),
            ("Harita", "Haritanın her satırı bir kelimenin dikkat dağılımı. Nedensel maskeyi açıp GPT'nin nasıl baktığını gör.", "at_done"),
        ], {"q": "Attention'da bir kelimenin çıktısı nasıl hesaplanır?",
            "options": ["En yüksek skorlu kelimenin kopyası olarak", "Değer vektörlerinin attention ağırlıklarıyla toplamı olarak",
                        "Bütün kelimelerin gömmelerinin ortalaması olarak", "Sorgu ile anahtarın farkı olarak"], "answer": 1}),
        "en": ([
            ("Words became numbers", "Every word has an embedding vector. The last two numbers are its position.", "at_embed"),
            ("Question, label, content", "Three vectors from each word: Q (what I look for), K (what I am), V (what I pass on).", "at_v"),
            ("Who matches whom?", "A word's question is compared with every label; softmax turns this into percentages.", "at_softmax"),
            ("Context", "The word gathers the information of the words it looks at. The pronoun now carries what it refers to.", "at_mix"),
            ("The map", "Every row of the map is one word's attention. Turn the causal mask on and see how GPT looks.", "at_done"),
        ], {"q": "In attention, how is a word's output computed?",
            "options": ["As a copy of the highest-scoring word", "As the sum of the value vectors weighted by attention",
                        "As the mean of all embeddings", "As the difference of query and key"], "answer": 1}),
    },
    "sampling": {
        "tr": ([
            ("Tek iş: sonraki kelime", "Bir dil modeli yalnızca şunu yapar: sonraki kelime için her adaya bir puan verir.", "sp_logits"),
            ("Sıcaklık", "Puanlar T'ye bölünüyor. Soldan T'yi değiştir ve çubukların nasıl değiştiğine bak.", "sp_temp"),
            ("Olasılık", "Softmax puanları olasılığa çeviriyor.", "sp_softmax"),
            ("Zar", "Rastgele bir sayı çekiliyor ve kelime seçiliyor. En olası kelime her zaman seçilmez!", "sp_sample"),
            ("Kelime kelime", "Seçilen kelime metne eklenip aynı döngü tekrar ediyor. ChatGPT de böyle yazar.", "sp_done"),
        ], {"q": "Sıcaklık (T) yükseltilince ne olur?",
            "options": ["Model her zaman en olası kelimeyi seçer", "Dağılım düzleşir ve olası olmayan kelimeler daha sık seçilir",
                        "Model daha hızlı çalışır", "Sözlük büyür"], "answer": 1}),
        "en": ([
            ("One job: the next word", "A language model does just this: it scores every candidate for the next word.", "sp_logits"),
            ("Temperature", "The scores are divided by T. Change T on the left and watch the bars change.", "sp_temp"),
            ("Probability", "Softmax turns the scores into probabilities.", "sp_softmax"),
            ("The dice", "A random number is drawn and a word is chosen. The likeliest word is not always picked!", "sp_sample"),
            ("Word by word", "The chosen word is appended and the same loop repeats. This is how ChatGPT writes too.", "sp_done"),
        ], {"q": "What happens when the temperature (T) goes up?",
            "options": ["The model always picks the likeliest word", "The distribution flattens and unlikely words are picked more often",
                        "The model runs faster", "The vocabulary grows"], "answer": 1}),
    },
}


def lesson(topic: str, lang: str):
    entry = L.get(topic, {})
    steps, quiz = entry.get(lang) or entry.get("en") or ([], None)
    return [{"title": t, "text": x, "phase": p} for t, x, p in steps], quiz
