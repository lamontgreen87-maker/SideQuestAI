/**
 * Lightweight geometric Swipe / Glide typing engine for LocalGravity's full on-screen PC keyboard.
 * Uses resampled polyline matching against key center coordinates + a compact English & tech/PC dictionary.
 */
(function (global) {
  // Compact high-frequency English + coding/Windows/PC-control dictionary (ordered roughly by priority)
  const RAW_WORDS = (
    "the be to of and a in that have i it for not on with he as you do at this but his by from they we say her she or an will my one all would there their what so up out if about who get which go me when make can like time no just him know take people into year your good some could them see other than then now look only come its over think also back after use two how our work first well way even new want because any these give day most us " +
    "is are was were been being am has had did does done doing go going gone went got getting make made making take took taken taking come came coming see saw seen seeing know knew known think thought find found tell told become became show showed shown leave left feel felt put bring brought begin began keep kept hold held write wrote written stand stood hear heard let mean meant set meet met run ran running pay paid sit sat speak spoke lie lead read grow lose fall send sent build built understand draw break spend cut rise drive buy wear choose " +
    "hello hi hey thanks thank please sorry yes yeah yep nope ok okay sure cool nice great awesome good bad fine right left up down top bottom open close start stop quit exit kill lock sleep restart shutdown reboot check test fix edit save load pull push run build install update upgrade delete remove clear copy paste undo redo search find replace select all enter tab shift ctrl alt space back next prev previous " +
    "what where why when how who which whose whom here there everywhere nowhere somewhere anywhere always never sometimes often usually maybe probably actually really very much more less most least too enough still already yet again soon later now today tonight tomorrow yesterday " +
    "computer pc laptop phone desktop screen monitor mouse cursor keyboard key keys click tap swipe slide drag scroll zoom window windows app apps program file files folder folders path drive disk memory ram cpu gpu vram fan temp temperature power battery wifi network internet tailscale port host server client local localhost portal browser tab tabs chrome edge firefox code vscode terminal powershell cmd bash shell script python pip node npm git github repo branch commit merge diff log logs error errors bug bugs warning crash fail failed pass passed working broken slow fast speed " +
    "model models ollama gemma qwen devstral llama local ai bot agent subagent chat prompt message plan artifact artifacts steps task tasks queue job training tune tuning finetune fine dataset epoch loss batch context token tokens vision photo image picture camera screenshot video audio sound volume mute play pause music youtube spotify discord steam game games twitch reddit google gmail email calendar notes docs pdf " +
    "can cant cannot dont doesnt didnt wont wouldnt shouldnt couldnt isnt arent wasnt werent havent hasnt hadnt im ive id ill youre youve youd youll hes shes its were theyve theyd theyll thats whats whos heres theres lets " +
    "able about above across add address after again against age ago agree air allow almost alone along already also although always among amount analysis animal another answer any anyone anything appear apply approach area argue arm around arrive art article artist assume attack attention attorney audience author authority available avoid away baby back bad bag ball bank bar base beat beautiful because become bed before begin behavior behind believe benefit best better between beyond big bill billion bit black blood blue board body book born both box boy break bring brother budget build building business busy buy call camera campaign cancer candidate capital car card care career carry case catch cause cell center central century certain certainly chair challenge chance change character charge check child choice choose church citizen city civil claim class clear clearly close coach cold collection college color come commercial common community company compare computer concern condition conference congress consider consumer contain continue control cost could country couple course court cover create crime cultural culture cup current customer cut dark data daughter day dead deal death debate decade decide decision deep defense degree democrat describe design despite detail determine develop development die difference different difficult dinner direction director discover discuss discussion disease doctor dog door down draw dream drive drop drug during each early east easy eat economic economy edge education effect effort eight either election else employee end energy enjoy enough enter entire environment environmental especially establish even evening event ever every everybody everyone everything evidence exactly example executive exist expect experience expert explain eye face fact factor fail fall family far fast father fear federal feel feeling few field fight figure fill film final finally financial find fine finger finish fire firm first fish five floor fly focus follow food foot force foreign forget form former forward four free friend from front full fund future game garden gas general generation get girl give glass global goal good government great green ground group grow growth guess gun guy hair half hand hang happen happy hard head health hear heart heat heavy help her here herself high him himself his history hit hold home hope hospital hot hotel hour house however huge human hundred husband idea identify image imagine impact important improve include including increase indeed indicate individual industry information inside instead institution interest interesting international interview into investment involve issue item itself job join just keep key kid kill kind kitchen know knowledge land language large last late later laugh law lawyer lay lead leader learn least leave left leg legal less let letter level lie life light like likely line list listen little live local long look lose loss lot love low machine magazine main maintain major majority make man manage management manager many market marriage material matter may maybe mean measure media medical meet meeting member memory mention message method middle might military million mind minute miss mission model modern moment money month more morning most mother mouth move movement movie much music must myself name nation national natural nature near nearly necessary need network never new news newspaper next nice night nine none nor north note nothing notice number occur off offer office officer official often oil okay old once one only onto open operation opportunity option order organization other others otherwise ought our ourselves out outside over own owner page pain painting paper parent part particular particularly partner party pass past patient pattern pay peace people per perform performance perhaps period person personal phone physical pick picture piece place plan plant play player point police policy political politics poor popular population position positive possible power practice prepare present president pressure pretty prevent price private probably problem process produce product production professional professor program project property protect prove provide public pull purpose push put quality question quick quickly quite race radio raise range rate rather reach read ready real reality realize really reason receive recent recently recognize record red reduce reflect region relate relationship religious remain remember remove report represent republican require research resource respond response responsibility rest result return reveal rich right rise risk road rock role room rule run safe same save say scene school science scientist score sea season seat second section security see seek seem sell send senior sense series serious serve service set seven several sex shake share she shoot short shot should shoulder show side sign significant similar simple simply since sing single sister sit site situation six size skill skin small smile social society soldier some somebody someone something sometimes son song soon sort sound source south southern space speak special specific speech spend sport spring staff stage stand standard star start state statement station stay step still stock stop store story strategy street strong structure student study stuff style subject success successful such suddenly suffer suggest summer support sure surface system table take talk task tax teach teacher team technology television tell ten tend term test than thank that their them themselves then theory there these they thing think third this those though thought thousand threat three through throughout throw thus time today together tonight too top total touch tough toward town trade traditional training travel treat treatment tree trial trip trouble true truth try turn twelve twenty two type under understand unit until up upon use usually value various very victim view violence visit voice vote wait walk wall want war watch water way we weapon wear week weight well west western what whatever when where whether which while white who whole whom whose why wide wife will win wind window wish with within without woman wonder word work worker world worry would write writer wrong yard yeah year yes yet you young your yourself " +
    "true false null none async await return import export class def function const let var try catch except finally while switch case break continue print console log debug info warn trace error json yaml html css sql http https api url route endpoint query param body header cookie token auth login logout user admin root sudo config env path port host ip dns vpn ssh ssl tls cert docker container pod kube linux ubuntu windows mac android ios home downloads documents desktop pictures videos music temp cache backup archive zip tar rar exe msi ps1 bat sh py js ts tsx jsx md txt csv log db sqlite postgres mysql redis mongo react vue next vite fastapi uvicorn flask django torch pytorch cuda rocm vulkan hip onnx gguf quant fp16 bf16 int8 int4 lora qlora sft rlhf eval bench prompt system tools stream chunk buffer socket fetch request response status code 200 400 401 403 404 500 " +
    "spear drawer keyboard swipe glide flick sling trackpad cursor monitor fullscreen portrait landscape brightness contrast dark light theme mode quick fast slow auto manual on off enable disable toggle refresh reload sync connect disconnect ping check verify monitor watch"
  );

  const DICT = Array.from(new Set(RAW_WORDS.trim().split(/\s+/))).filter((w) => w.length >= 2);
  const DICT_SET = new Set(DICT);
  const WORD_RANK = new Map();
  DICT.forEach((w, idx) => WORD_RANK.set(w, idx));

  // Direct high-confidence fixes (common typos + contractions)
  const DIRECT_FIXES = {
    teh: "the",
    hte: "the",
    taht: "that",
    tht: "that",
    thier: "their",
    ther: "there",
    wich: "which",
    whcih: "which",
    becuase: "because",
    becasue: "because",
    beacuse: "because",
    recieve: "receive",
    definately: "definitely",
    seperate: "separate",
    occured: "occurred",
    untill: "until",
    wiht: "with",
    wtih: "with",
    adn: "and",
    nad: "and",
    fo: "of",
    ot: "to",
    yuor: "your",
    yuo: "you",
    jsut: "just",
    knwo: "know",
    wrok: "work",
    waht: "what",
    whta: "what",
    hwat: "what",
    wehn: "when",
    wher: "where",
    woudl: "would",
    coudl: "could",
    shoudl: "should",
    freind: "friend",
    peopel: "people",
    plz: "please",
    pls: "please",
    thx: "thanks",
    drawr: "drawer",
    keybaord: "keyboard",
    keybord: "keyboard",
    mous: "mouse",
    scren: "screen",
    screeen: "screen",
    windwos: "windows",
    pyhton: "python",
    pytohn: "python",
    olama: "ollama",
    crome: "chrome",
    chrom: "chrome",
    trminal: "terminal",
    termnal: "terminal",
    compter: "computer",
    computr: "computer",
    im: "I'm",
    ive: "I've",
    id: "I'd",
    ill: "I'll",
    dont: "don't",
    doesnt: "doesn't",
    didnt: "didn't",
    cant: "can't",
    wont: "won't",
    wouldnt: "wouldn't",
    shouldnt: "shouldn't",
    couldnt: "couldn't",
    isnt: "isn't",
    arent: "aren't",
    wasnt: "wasn't",
    werent: "weren't",
    havent: "haven't",
    hasnt: "hasn't",
    hadnt: "hadn't",
    youre: "you're",
    youve: "you've",
    youd: "you'd",
    youll: "you'll",
    hes: "he's",
    shes: "she's",
    theyre: "they're",
    theyve: "they've",
    theyd: "they'd",
    theyll: "they'll",
    weve: "we've",
    thats: "that's",
    whats: "what's",
    whos: "who's",
    heres: "here's",
    theres: "there's",
    lets: "let's",
    i: "I",
  };

  // Words/commands that should never be aggressively autocorrected away
  const SAFE_CLI_WORDS = new Set([
    "cd", "ls", "ps", "cp", "mv", "rm", "vi", "sh", "py", "js", "ts", "go", "ip", "id",
    "dir", "cls", "cat", "pwd", "git", "npm", "pip", "npx", "wsl", "ssh", "scp", "env",
    "cmd", "exe", "bat", "ps1", "log", "txt", "md", "db", "sql", "cpu", "gpu", "ram",
    "ai", "ok", "hi", "no", "go", "up", "to", "in", "on", "at", "by", "or", "an", "as",
    "of", "is", "it", "be", "we", "he", "me", "my", "so", "do", "if", "us",
  ]);

  // Precomputed normalized QWERTY key coordinates for adjacency-weighted typo distance
  const QWERTY_POS = {};
  ["qwertyuiop", "asdfghjkl", "zxcvbnm"].forEach((row, r) => {
    for (let c = 0; c < row.length; c++) {
      QWERTY_POS[row[c]] = { x: c + r * 0.35, y: r };
    }
  });

  function keySubCost(a, b) {
    if (a === b) return 0;
    const pa = QWERTY_POS[a];
    const pb = QWERTY_POS[b];
    if (!pa || !pb) return 1;
    const dist = Math.hypot(pa.x - pb.x, pa.y - pb.y);
    if (dist <= 1.25) return 0.45; // Adjacent fat-finger key
    if (dist <= 2.1) return 0.78;
    return 1.05;
  }

  function weightedDamerau(a, b, maxCost) {
    const la = a.length;
    const lb = b.length;
    if (Math.abs(la - lb) > Math.ceil(maxCost)) return maxCost + 1;
    const dp = Array.from({ length: la + 1 }, () => new Float32Array(lb + 1));
    for (let i = 0; i <= la; i++) dp[i][0] = i;
    for (let j = 0; j <= lb; j++) dp[0][j] = j;

    for (let i = 1; i <= la; i++) {
      let rowMin = 999;
      for (let j = 1; j <= lb; j++) {
        const sub = dp[i - 1][j - 1] + keySubCost(a[i - 1], b[j - 1]);
        const del = dp[i - 1][j] + 0.92;
        const ins = dp[i][j - 1] + 0.92;
        let best = Math.min(sub, del, ins);
        if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
          best = Math.min(best, dp[i - 2][j - 2] + 0.55); // Transposition
        }
        dp[i][j] = best;
        if (best < rowMin) rowMin = best;
      }
      if (rowMin > maxCost + 0.5) return maxCost + 1;
    }
    return dp[la][lb];
  }

  function matchCase(raw, replacement) {
    if (!raw || !replacement) return replacement;
    if (replacement[0] === "I" && (replacement === "I" || replacement.startsWith("I'"))) {
      return raw === raw.toUpperCase() && raw.length > 1 ? replacement.toUpperCase() : replacement;
    }
    if (raw.length > 1 && raw === raw.toUpperCase()) return replacement.toUpperCase();
    if (raw[0] === raw[0].toUpperCase() && raw[0] !== raw[0].toLowerCase()) {
      return replacement[0].toUpperCase() + replacement.slice(1);
    }
    return replacement;
  }

  /**
   * Return { auto: string|null, suggestions: string[] } for a typed word.
   * `auto` is non-null only when confident enough to auto-replace on Space/Enter/punctuation.
   */
  function autocorrectWord(rawWord) {
    if (!rawWord) return { auto: null, suggestions: [] };
    // Skip paths, flags, numbers, or mixed-symbol tokens
    if (!/^[A-Za-z']+$/.test(rawWord)) return { auto: null, suggestions: [] };

    const low = rawWord.toLowerCase();
    if (DIRECT_FIXES[low]) {
      const fixed = matchCase(rawWord, DIRECT_FIXES[low]);
      return { auto: fixed !== rawWord ? fixed : null, suggestions: [fixed] };
    }

    if (SAFE_CLI_WORDS.has(low)) {
      return { auto: null, suggestions: [] };
    }

    // Exact valid dictionary word -> still offer longer prefix completions if typing
    const isExact = DICT_SET.has(low);
    const prefixes = [];
    if (low.length >= 2) {
      for (const w of DICT) {
        if (w.length > low.length && w.startsWith(low)) {
          prefixes.push(matchCase(rawWord, w));
          if (prefixes.length >= 3) break;
        }
      }
    }
    if (isExact) {
      return { auto: null, suggestions: prefixes };
    }

    if (low.length < 3) {
      return { auto: null, suggestions: prefixes };
    }

    // Deduplicate tripled letters first (e.g. "helllo" -> "hello")
    const dedup = low.replace(/(.)\1{2,}/g, "$1$1");
    if (dedup !== low && DICT_SET.has(dedup)) {
      const fixed = matchCase(rawWord, dedup);
      return { auto: fixed, suggestions: [fixed, ...prefixes].slice(0, 4) };
    }
    const dedup1 = low.replace(/(.)\1{2,}/g, "$1");
    if (dedup1 !== low && DICT_SET.has(dedup1)) {
      const fixed = matchCase(rawWord, dedup1);
      return { auto: fixed, suggestions: [fixed, ...prefixes].slice(0, 4) };
    }

    const maxCost = low.length <= 4 ? 1.15 : low.length <= 7 ? 1.65 : 2.15;
    const scored = [];
    for (const w of DICT) {
      if (Math.abs(w.length - low.length) > 2) continue;
      const dist = weightedDamerau(low, w, maxCost);
      if (dist <= maxCost) {
        const firstBonus = w[0] === low[0] ? -0.18 : 0.12;
        const freqPenalty = (WORD_RANK.get(w) || 600) * 0.00025;
        scored.push({ word: w, dist, score: dist + firstBonus + freqPenalty });
      }
    }
    scored.sort((a, b) => a.score - b.score);

    const suggs = [];
    for (const s of scored.slice(0, 4)) {
      const cased = matchCase(rawWord, s.word);
      if (!suggs.includes(cased)) suggs.push(cased);
    }
    for (const p of prefixes) {
      if (!suggs.includes(p) && suggs.length < 4) suggs.push(p);
    }

    // Only auto-replace when top match is clearly close
    const autoThreshold = low.length <= 4 ? 0.95 : low.length <= 7 ? 1.35 : 1.75;
    const auto = scored.length > 0 && scored[0].dist <= autoThreshold ? matchCase(rawWord, scored[0].word) : null;
    return { auto: auto && auto !== rawWord ? auto : null, suggestions: suggs.slice(0, 4) };
  }

  const SAMPLES = 20;

  function resample(points, n) {
    if (!points.length) return [];
    if (points.length === 1) return Array.from({ length: n }, () => ({ x: points[0].x, y: points[0].y }));
    const cum = [0];
    for (let i = 1; i < points.length; i++) {
      cum.push(cum[i - 1] + Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y));
    }
    const total = cum[cum.length - 1];
    if (total < 1e-4) return Array.from({ length: n }, () => ({ x: points[0].x, y: points[0].y }));

    const out = [];
    for (let s = 0; s < n; s++) {
      const target = (s / (n - 1)) * total;
      let j = 1;
      while (j < cum.length - 1 && cum[j] < target) j++;
      const segLen = cum[j] - cum[j - 1] || 1;
      const t = Math.max(0, Math.min(1, (target - cum[j - 1]) / segLen));
      out.push({
        x: points[j - 1].x + (points[j].x - points[j - 1].x) * t,
        y: points[j - 1].y + (points[j].y - points[j - 1].y) * t,
      });
    }
    return out;
  }

  function decodeSwipe(rawPoints, keyCenters, keyWidth, visitedLetters) {
    if (!rawPoints || rawPoints.length < 2) return [];
    const startPt = rawPoints[0];
    const endPt = rawPoints[rawPoints.length - 1];
    const sampledInput = resample(rawPoints, SAMPLES);
    const maxEndDist = Math.max(42, keyWidth * 1.45);
    const visitedSet = new Set(visitedLetters || []);

    const scored = [];
    for (const word of DICT) {
      const firstPt = keyCenters[word[0]];
      const lastPt = keyCenters[word[word.length - 1]];
      if (!firstPt || !lastPt) continue;

      const dStart = Math.hypot(startPt.x - firstPt.x, startPt.y - firstPt.y);
      if (dStart > maxEndDist) continue;
      const dEnd = Math.hypot(endPt.x - lastPt.x, endPt.y - lastPt.y);
      if (dEnd > maxEndDist) continue;

      // Build ideal word polyline (dedup consecutive identical letters)
      const wPts = [];
      let prevCh = "";
      let missingCenter = false;
      for (let i = 0; i < word.length; i++) {
        const ch = word[i];
        if (ch === prevCh) continue;
        prevCh = ch;
        const p = keyCenters[ch];
        if (!p) {
          missingCenter = true;
          break;
        }
        wPts.push(p);
      }
      if (missingCenter || wPts.length === 0) continue;

      const sampledWord = resample(wPts, SAMPLES);
      let sumDist = 0;
      for (let i = 0; i < SAMPLES; i++) {
        sumDist += Math.hypot(sampledInput[i].x - sampledWord[i].x, sampledInput[i].y - sampledWord[i].y);
      }
      const meanDist = sumDist / SAMPLES;

      // Reward words whose distinct letters were actually touched along the swipe
      let hitCount = 0;
      for (const ch of new Set(word)) {
        if (visitedSet.has(ch)) hitCount++;
      }
      const coverage = hitCount / Math.max(1, new Set(word).size);
      const freqPenalty = (WORD_RANK.get(word) || 500) * 0.004;
      const score = meanDist + dStart * 0.35 + dEnd * 0.35 - coverage * (keyWidth * 0.42) + freqPenalty;
      scored.push({ word, score });
    }

    scored.sort((a, b) => a.score - b.score);
    const top = scored.slice(0, 4).map((s) => s.word);

    // Fallback to raw visited letters for short tech acronyms/commands (e.g., cd, ls, ps, dir)
    if (visitedLetters && visitedLetters.length >= 2) {
      const compact = visitedLetters.join("");
      if (!top.includes(compact) && compact.length <= 5) {
        if (top.length === 0) top.push(compact);
        else if (top.length < 4) top.push(compact);
      }
    }
    return top.slice(0, 4);
  }

  global.LGSwipe = {
    decodeSwipe,
    autocorrectWord,
    DICT_SIZE: DICT.length,
  };
})(window);
