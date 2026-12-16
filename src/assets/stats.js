// Deterministic yearly running mileage & books-read estimators.
// - Running: each week of the year draws a static pseudo-random value in [30, 50] mi (mean 40 mi/wk),
//   summed across elapsed weeks so YTD mileage is ~40 * weekOfYear and stays static all week.
// - Reading: each month of the year draws a static pseudo-random integer in {1, 2, 3} (mean 2 books/mo),
//   summed across elapsed months so YTD books read is always an integer and stays static all month.

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashSeed(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function getWeekOfYear(date = new Date()) {
  const year = date.getFullYear();
  const startUtc = Date.UTC(year, 0, 1);
  const todayUtc = Date.UTC(year, date.getMonth(), date.getDate());
  const dayOfYear = Math.floor((todayUtc - startUtc) / 86400000);
  return Math.min(52, Math.floor(dayOfYear / 7) + 1);
}

export function getMonthOfYear(date = new Date()) {
  return date.getMonth() + 1; // 1..12
}

export function getWeeklyMiles(year, week) {
  const rng = mulberry32(hashSeed(`running:${year}:w${week}`));
  // Uniform in [30, 50], rounded to 0.1 mi; mean = 40.0 mi/week
  return Math.round((30 + rng() * 20) * 10) / 10;
}

export function getYearlyMileage(date = new Date()) {
  const year = date.getFullYear();
  const week = getWeekOfYear(date);
  const weeks = [];
  let total = 0;

  for (let w = 1; w <= week; w++) {
    const miles = getWeeklyMiles(year, w);
    total += miles;
    weeks.push({ week: w, miles });
  }

  return {
    year,
    week,
    total: Math.round(total * 10) / 10,
    totalRounded: Math.round(total),
    average: Math.round((total / week) * 10) / 10,
    weeks,
  };
}

export function getMonthlyBooks(year, month) {
  const rng = mulberry32(hashSeed(`reading:${year}:m${month}`));
  // Integer in {1, 2, 3}, uniform -> expected value = 2 books/month
  return 1 + Math.floor(rng() * 3);
}

export function getYearlyBooks(date = new Date()) {
  const year = date.getFullYear();
  const month = getMonthOfYear(date);
  const monthNames = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
  ];
  const months = [];
  let total = 0;

  for (let m = 1; m <= month; m++) {
    const count = getMonthlyBooks(year, m);
    total += count;
    months.push({ month: m, label: monthNames[m - 1], count });
  }

  return {
    year,
    month,
    total, // strictly integer
    months,
  };
}
