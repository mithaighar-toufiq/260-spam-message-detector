"use strict";

/* 260 Spam Message Detector - multinomial Naive Bayes, trained in-browser.
   Local only: no network, no cloud LLM. Accuracy is measured on a
   held-out test split and displayed exactly as measured. */

var SPAM = [
  "Congratulations you have won a free cash prize claim your reward now",
  "Winner winner claim your free gift card before this offer expires today",
  "You won 100000 rupees in our lucky draw click the link to claim cash",
  "Free recharge offer only today send your number and win bonus cash instantly",
  "Urgent your account will be blocked verify your password and bank details now",
  "Claim your free lottery prize money now limited offer for lucky winners",
  "Earn money from home guaranteed income no investment click here to start earning",
  "Cheap loans approved instantly no documents required apply now and get cash today",
  "You are selected for a free smartphone prize pay small delivery fee to claim",
  "Double your money in seven days guaranteed profit investment scheme join now",
  "Free entry to win a luxury car text WIN to claim your prize entry",
  "Your sim card won a cash reward call now to collect your free prize",
  "Limited time discount sale buy one get one free offer ends tonight hurry",
  "Get rich quick secret method earn thousands daily from your phone guaranteed",
  "Your bank account is suspended click the link and enter your card pin to verify",
  "Free movie tickets for lucky customers claim now before the offer closes",
  "Work from home and earn weekly salary no experience needed apply through link",
  "You have an unclaimed refund waiting claim your money back click here now",
  "Special offer just for you free data pack activated claim bonus before midnight",
  "Win gold coins in our festival lucky draw register now free entry for winners",
  "Your parcel is held pay customs fee through this link to release delivery now",
  "Instant personal loan with zero interest approved for you apply in one minute",
  "Free holiday trip winner selected claim your travel voucher prize today itself",
  "Crypto investment doubles profit guaranteed join our trading group earn daily returns",
  "Your electricity connection will be cut tonight pay bill through this link urgently",
  "Claim free shopping voucher worth rupees for our store anniversary sale offer",
  "You won a free laptop in the online contest share your address to claim prize",
  "Make money online easy income from mobile apps download now and start earning cash",
  "Final notice your prize money expires today call now to claim your reward",
  "Free insurance policy for selected customers no premium pay claim offer now",
  "Send your otp to verify and receive cashback reward in your wallet instantly",
  "Jackpot alert lucky number selected win big cash prize claim before offer ends"
];

var HAM = [
  "Hi mom I reached home safely will call you after dinner tonight",
  "Please send the meeting notes when you get time tomorrow morning",
  "The train is running late by twenty minutes see you at the station",
  "Happy birthday hope you have a wonderful day with family and friends",
  "Can we reschedule our study session to Sunday afternoon please",
  "I bought vegetables and milk from the market on my way home",
  "Your appointment with the doctor is confirmed for Friday at ten",
  "Please review the attached report and share your comments by evening",
  "The library book is due next week do not forget to return it",
  "We are planning a family trip next month let me know your leave dates",
  "Class is cancelled today because the teacher is unwell stay home",
  "I will pick you up from the bus stop at six in the evening",
  "Thanks for helping me with the project presentation yesterday it went well",
  "Please water the plants while I am away this weekend",
  "The exam timetable is published check the college notice board tomorrow",
  "Lunch is ready come downstairs before the food gets cold",
  "I sent the photos from the wedding album to your email address",
  "Remember to bring your notebook and pen for the workshop session",
  "Our team practice moved to the school ground this Saturday morning",
  "Please call the plumber the kitchen tap is leaking again today",
  "I finished reading the novel you lent me it was really good",
  "Grandma is visiting us next week please clean the guest room",
  "The bus to the city leaves every hour from the main road stop",
  "Let us meet at the park near your house after your office work",
  "I need the recipe for that rice dish you cooked last Sunday",
  "Your courier parcel was delivered to the security desk this morning",
  "Please submit the assignment before the deadline on Monday evening",
  "We watched a good film together last night at home with cousins",
  "The weather report says rain tomorrow carry an umbrella to college",
  "I will transfer the rent money to your account on the first",
  "Please remind me to buy notebooks and pens before school reopens",
  "Dinner at our place on Saturday bring your sister along too"
];

var DATASET = [];
SPAM.forEach(function (text, i) { DATASET.push({ text: text, label: "spam", split: i % 4 === 3 ? "test" : "train" }); });
HAM.forEach(function (text, i) { DATASET.push({ text: text, label: "ham", split: i % 4 === 3 ? "test" : "train" }); });

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function tokenize(text) {
  var m = String(text).toLowerCase().match(/[a-z0-9]+/g);
  return m || [];
}

/* Multinomial Naive Bayes with Laplace smoothing (alpha = 1).
   Training data = embedded train split + any user-added examples.
   The embedded test split is never trained on. */
function trainModel(extraExamples) {
  var trainSet = DATASET.filter(function (d) { return d.split === "train"; })
    .concat(extraExamples || []);
  var model = {
    docCount: { spam: 0, ham: 0 },
    wordCount: { spam: {}, ham: {} },
    totalWords: { spam: 0, ham: 0 },
    vocab: {},
    trainSize: trainSet.length
  };
  trainSet.forEach(function (doc) {
    model.docCount[doc.label] += 1;
    tokenize(doc.text).forEach(function (w) {
      model.wordCount[doc.label][w] = (model.wordCount[doc.label][w] || 0) + 1;
      model.totalWords[doc.label] += 1;
      model.vocab[w] = true;
    });
  });
  model.vocabSize = Object.keys(model.vocab).length;
  var totalDocs = model.docCount.spam + model.docCount.ham;
  model.logPrior = {
    spam: Math.log(model.docCount.spam / totalDocs),
    ham: Math.log(model.docCount.ham / totalDocs)
  };
  return model;
}

function logWordProb(model, word, label) {
  var count = model.wordCount[label][word] || 0;
  return Math.log((count + 1) / (model.totalWords[label] + model.vocabSize));
}

function classify(model, text) {
  var tokens = tokenize(text);
  if (tokens.length < 2) throw new Error("Enter a message of at least 2 words to classify.");
  var logScore = { spam: model.logPrior.spam, ham: model.logPrior.ham };
  var counts = {};
  var unseen = [];
  tokens.forEach(function (w) {
    counts[w] = (counts[w] || 0) + 1;
    if (model.vocab[w]) {
      logScore.spam += logWordProb(model, w, "spam");
      logScore.ham += logWordProb(model, w, "ham");
    } else if (unseen.indexOf(w) === -1) {
      unseen.push(w);
    }
  });
  var maxLog = Math.max(logScore.spam, logScore.ham);
  var expSpam = Math.exp(logScore.spam - maxLog);
  var expHam = Math.exp(logScore.ham - maxLog);
  var spamProbability = expSpam / (expSpam + expHam);
  var evidence = Object.keys(counts)
    .filter(function (w) { return model.vocab[w]; })
    .map(function (w) {
      var perWord = logWordProb(model, w, "spam") - logWordProb(model, w, "ham");
      return { word: w, count: counts[w], perWord: perWord, contribution: perWord * counts[w] };
    })
    .sort(function (a, b) { return Math.abs(b.contribution) - Math.abs(a.contribution); });
  return {
    label: spamProbability >= 0.5 ? "spam" : "ham",
    spamProbability: spamProbability,
    logScore: logScore,
    evidence: evidence,
    unseen: unseen,
    tokenCount: tokens.length
  };
}

function evaluate(model) {
  var testSet = DATASET.filter(function (d) { return d.split === "test"; });
  var tp = 0, fp = 0, tn = 0, fn = 0;
  var mistakes = [];
  testSet.forEach(function (doc) {
    var predicted = classify(model, doc.text).label;
    if (doc.label === "spam" && predicted === "spam") tp++;
    else if (doc.label === "spam") { fn++; mistakes.push(doc); }
    else if (predicted === "spam") { fp++; mistakes.push(doc); }
    else tn++;
  });
  var total = testSet.length;
  var accuracy = total ? (tp + tn) / total : 0;
  var precision = tp + fp ? tp / (tp + fp) : 0;
  var recall = tp + fn ? tp / (tp + fn) : 0;
  var f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  return {
    testSize: total, tp: tp, fp: fp, tn: tn, fn: fn,
    accuracy: accuracy, precision: precision, recall: recall, f1: f1,
    mistakes: mistakes
  };
}

function makeStore(key) {
  var memory = null;
  return {
    load: function () {
      try {
        var raw = localStorage.getItem(key);
        var parsed = raw ? JSON.parse(raw) : [];
        memory = Array.isArray(parsed) ? parsed : [];
        return memory;
      } catch (e) { return memory || []; }
    },
    save: function (list) {
      memory = list.slice(0, 100);
      try { localStorage.setItem(key, JSON.stringify(memory)); } catch (e) { /* keep in-memory copy */ }
    }
  };
}
var customStore = makeStore("t260-custom");
var historyStore = makeStore("t260-history");

function $(id) { return document.getElementById(id); }
var model = null;

function pct(x) { return (Math.round(x * 1000) / 10) + "%"; }

function renderModelReport() {
  var report = evaluate(model);
  var trainSpam = DATASET.filter(function (d) { return d.split === "train" && d.label === "spam"; }).length;
  var trainHam = DATASET.filter(function (d) { return d.split === "train" && d.label === "ham"; }).length;
  var stats = [
    [pct(report.accuracy), "Held-out accuracy", true],
    [report.tp + report.tn + " of " + report.testSize, "Test correct", false],
    [pct(report.precision), "Precision", false],
    [pct(report.recall), "Recall", false],
    [pct(report.f1), "F1 score", false],
    [model.trainSize, "Training messages", false],
    [model.vocabSize, "Vocabulary words", false]
  ];
  $("modelStats").innerHTML = stats.map(function (s) {
    return '<div class="stat' + (s[2] ? " highlight" : "") + '"><b>' + escapeHtml(s[0]) +
      "</b><span>" + escapeHtml(s[1]) + "</span></div>";
  }).join("");
  $("confusionBody").innerHTML =
    "<tr><th>Actual spam</th><td>" + report.tp + "</td><td>" + report.fn + "</td></tr>" +
    "<tr><th>Actual not spam</th><td>" + report.fp + "</td><td>" + report.tn + "</td></tr>";
  $("splitNote").textContent = "Split: every 4th message of each class is held out for testing, so the model trains on " +
    trainSpam + " spam + " + trainHam + " not-spam embedded messages" +
    (customStore.load().length ? " plus your " + customStore.load().length + " added example(s)" : "") +
    " and is measured on " + report.testSize + " test messages it never trained on. " +
    (report.mistakes.length
      ? "It currently misclassifies " + report.mistakes.length + " of them - that is the honest result on this small dataset."
      : "It currently gets every held-out message right on this small, clean dataset - do not expect that on real-world messages.");
  return report;
}

function renderDataset() {
  var filter = $("datasetFilter").value;
  var rows = DATASET.filter(function (d) {
    if (filter === "all") return true;
    if (filter === "spam" || filter === "ham") return d.label === filter;
    return d.split === filter;
  });
  $("datasetCount").textContent = "Showing " + rows.length + " of " + DATASET.length +
    " embedded messages (32 spam, 32 not spam). Test messages are marked and are never trained on.";
  $("datasetList").innerHTML = rows.map(function (d) {
    return '<div class="msg"><span class="tag ' + d.label + '">' + (d.label === "spam" ? "Spam" : "Not spam") +
      '</span><span class="tag ' + (d.split === "test" ? "test" : "") + '">' + d.split + "</span>" +
      escapeHtml(d.text) + "</div>";
  }).join("");
}

function renderCustom() {
  var list = customStore.load();
  var box = $("customList");
  if (!list.length) { box.innerHTML = '<p class="muted">You have not added any examples yet.</p>'; return; }
  box.innerHTML = "";
  list.forEach(function (entry, idx) {
    var div = document.createElement("div");
    div.className = "msg";
    var tag = document.createElement("span");
    tag.className = "tag " + entry.label;
    tag.textContent = entry.label === "spam" ? "Spam" : "Not spam";
    div.appendChild(tag);
    div.appendChild(document.createTextNode(entry.text));
    var del = document.createElement("button");
    del.type = "button";
    del.textContent = "Remove";
    del.addEventListener("click", function () {
      var current = customStore.load();
      current.splice(idx, 1);
      customStore.save(current);
      retrain();
    });
    div.appendChild(del);
    box.appendChild(div);
  });
}

function renderHistory() {
  var list = historyStore.load();
  var box = $("historyList");
  if (!list.length) { box.innerHTML = '<p class="muted">No classifications yet.</p>'; return; }
  box.innerHTML = list.map(function (h) {
    return '<div class="msg"><span class="tag ' + h.label + '">' + (h.label === "spam" ? "Spam" : "Not spam") +
      "</span>" + escapeHtml(h.text) + ' <span class="muted">(spam probability ' + pct(h.spamProbability) + ")</span></div>";
  }).join("");
}

function retrain() {
  model = trainModel(customStore.load());
  renderModelReport();
  renderCustom();
}

function onClassify() {
  $("errorMsg").textContent = "";
  try {
    var text = $("inputText").value.trim();
    var result = classify(model, text);
    $("resultBox").hidden = false;
    var badge = $("verdictBadge");
    badge.textContent = result.label === "spam" ? "SPAM" : "NOT SPAM";
    badge.className = "badge " + result.label;
    $("probFill").style.width = (result.spamProbability * 100) + "%";
    $("probText").textContent = "Spam probability: " + pct(result.spamProbability) +
      " - not-spam probability: " + pct(1 - result.spamProbability) +
      " (from " + result.evidence.length + " known word(s) out of " + result.tokenCount + " total)";
    $("evidenceBody").innerHTML = result.evidence.length ? result.evidence.map(function (e) {
      return "<tr><td>" + escapeHtml(e.word) + "</td><td>" + e.count + "</td><td>" +
        (e.contribution >= 0 ? "+" : "") + e.contribution.toFixed(3) + '</td><td class="' +
        (e.contribution >= 0 ? "pushSpam" : "pushHam") + '">' +
        (e.contribution >= 0 ? "Spam" : "Not spam") + "</td></tr>";
    }).join("") : '<tr><td colspan="4">No known words - the verdict comes only from the class prior, so treat it as a coin flip.</td></tr>';
    $("unseenMsg").textContent = result.unseen.length
      ? "Unseen words (never in training, ignored): " + result.unseen.join(", ")
      : "Every word in this message was seen during training.";
    var history = historyStore.load();
    history.unshift({ text: text, label: result.label, spamProbability: result.spamProbability });
    historyStore.save(history);
    renderHistory();
  } catch (err) {
    $("errorMsg").textContent = err.message;
  }
}

function init() {
  retrain();
  renderDataset();
  renderHistory();
  $("btnClassify").addEventListener("click", onClassify);
  $("btnClear").addEventListener("click", function () {
    $("inputText").value = "";
    $("resultBox").hidden = true;
    $("errorMsg").textContent = "";
  });
  $("btnSampleSpam").addEventListener("click", function () {
    $("inputText").value = "Congratulations winner you won free cash prize claim your reward now click the link offer expires today";
    onClassify();
  });
  $("btnSampleHam").addEventListener("click", function () {
    $("inputText").value = "Hi please send the meeting notes tomorrow morning and bring your notebook for the workshop";
    onClassify();
  });
  $("btnAddTrain").addEventListener("click", function () {
    var text = $("trainText").value.trim();
    if (tokenize(text).length < 2) {
      $("trainMsg").textContent = "Enter an example of at least 2 words.";
      return;
    }
    var list = customStore.load();
    list.unshift({ text: text, label: $("trainLabel").value });
    customStore.save(list);
    $("trainText").value = "";
    retrain();
    $("trainMsg").textContent = "Example added and model retrained. Training set is now " + model.trainSize +
      " messages. Held-out accuracy above was re-measured on the same untouched test set.";
  });
  $("btnResetCustom").addEventListener("click", function () {
    customStore.save([]);
    retrain();
    $("trainMsg").textContent = "Your examples were removed and the model was retrained on the embedded training split only.";
  });
  $("datasetFilter").addEventListener("change", renderDataset);
  $("btnClearHistory").addEventListener("click", function () {
    historyStore.save([]);
    renderHistory();
  });
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
}

window.SpamDetector = {
  DATASET: DATASET,
  tokenize: tokenize,
  trainModel: trainModel,
  classify: classify,
  evaluate: evaluate
};
