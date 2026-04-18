const pptxgen = require('pptxgenjs');
const {
  imageSizingContain,
  warnIfSlideHasOverlaps,
  warnIfSlideElementsOutOfBounds,
  safeOuterShadow,
} = require('/home/oai/skills/slides/pptxgenjs_helpers');
const fs = require('fs');
const path = require('path');

const ROOT = '/mnt/data/amazon_ml_project';
const FIG = path.join(ROOT, 'figures');
const RESULTS = path.join(ROOT, 'results');
const summary = JSON.parse(fs.readFileSync(path.join(RESULTS, 'summary.json'), 'utf8'));
const modelCsv = fs.readFileSync(path.join(ROOT, 'model_comparison.csv'), 'utf8').trim().split('\n').slice(1).map(line => {
  const parts = [];
  let cur = '';
  let inQuotes = false;
  for (const ch of line) {
    if (ch === '"') inQuotes = !inQuotes;
    else if (ch === ',' && !inQuotes) { parts.push(cur); cur = ''; }
    else cur += ch;
  }
  parts.push(cur);
  return {
    model: parts[0],
    cvf1: parts[1],
    acc: parts[2],
    prec: parts[3],
    rec: parts[4],
    f1: parts[5],
    auc: parts[6]
  };
});

const pptx = new pptxgen();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'OpenAI';
pptx.company = 'OpenAI';
pptx.subject = 'Amazon Sale Report machine learning project';
pptx.title = 'Amazon Sale Report Final Presentation';
pptx.lang = 'en-US';
pptx.theme = {
  headFontFace: 'Aptos Display',
  bodyFontFace: 'Aptos',
  lang: 'en-US'
};

const C = {
  navy: '0F172A',
  teal: '0F766E',
  teal2: '14B8A6',
  gold: 'F59E0B',
  slate: '475569',
  light: 'F8FAFC',
  line: 'CBD5E1',
  white: 'FFFFFF',
  green: '166534'
};

function addBase(slide, title, subtitle) {
  slide.background = { color: C.light };
  slide.addShape(pptx.ShapeType.rect, { x: 0, y: 0, w: 13.333, h: 0.26, fill: { color: C.navy }, line: { color: C.navy } });
  slide.addText(title, { x: 0.55, y: 0.34, w: 8.8, h: 0.38, fontFace: 'Aptos Display', fontSize: 28, color: C.navy, bold: true, margin: 0 });
  if (subtitle) {
    slide.addText(subtitle, { x: 0.55, y: 0.84, w: 8.7, h: 0.20, fontSize: 13, color: C.slate, margin: 0 });
  }
  slide.addShape(pptx.ShapeType.line, { x: 0.55, y: 1.1, w: 12.2, h: 0, line: { color: C.line, pt: 1 } });
}

function addBulletList(slide, items, x, y, w, h, fontSize=18, color=C.navy) {
  const runs = [];
  items.forEach((t, i) => {
    runs.push({ text: t, options: { bullet: { indent: fontSize * 0.9 }, hanging: 2, breakLine: true } });
  });
  slide.addText(runs, { x, y, w, h, fontSize, color, breakLine: false, valign: 'top', margin: 0.06, paraSpaceAfterPt: 10 });
}

function addMetricCard(slide, x, y, w, h, title, value, accent=C.teal) {
  slide.addShape(pptx.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: C.white }, line: { color: C.line, pt: 1 }, shadow: safeOuterShadow('000000', 0.14, 45, 1, 0.5) });
  slide.addShape(pptx.ShapeType.rect, { x: x+0.02, y: y+0.02, w: 0.12, h: h-0.04, fill: { color: accent }, line: { color: accent, pt: 0 } });
  slide.addText(title, { x: x+0.28, y: y+0.18, w: w-0.4, h: 0.22, fontSize: 13, color: C.slate, bold: true, margin: 0 });
  slide.addText(value, { x: x+0.28, y: y+0.43, w: w-0.4, h: 0.32, fontSize: 25, color: C.navy, bold: true, margin: 0 });
}

// Slide 1
{
  const slide = pptx.addSlide();
  slide.background = { color: C.navy };
  slide.addShape(pptx.ShapeType.rect, { x: 0, y: 0, w: 13.333, h: 0.28, fill: { color: C.teal2 }, line: { color: C.teal2 } });
  slide.addText('Amazon Sale Report', { x: 0.75, y: 1.0, w: 7.3, h: 0.7, fontFace: 'Aptos Display', fontSize: 30, color: C.white, bold: true, margin: 0 });
  slide.addText('Final Machine Learning Project', { x: 0.75, y: 1.75, w: 7.6, h: 0.5, fontFace: 'Aptos Display', fontSize: 23, color: 'D1FAE5', bold: true, margin: 0 });
  slide.addText('Binary classification • predict successful delivery vs cancelled/returned orders\nReplace with your team member names before submission', { x: 0.75, y: 2.45, w: 5.9, h: 0.9, fontSize: 17, color: 'E2E8F0', breakLine: true, margin: 0 });
  addMetricCard(slide, 0.75, 4.35, 2.3, 1.05, 'Raw rows', summary.raw_rows.toLocaleString(), C.gold);
  addMetricCard(slide, 3.25, 4.35, 2.3, 1.05, 'Completed orders', summary.completed_orders_used.toLocaleString(), C.teal2);
  addMetricCard(slide, 5.75, 4.35, 2.3, 1.05, 'Best model', summary.best_model, C.teal);
  slide.addText('Date range: 31 Mar 2022 – 29 Jun 2022', { x: 0.78, y: 5.65, w: 4.8, h: 0.25, fontSize: 14, color: 'CBD5E1', margin: 0 });
  slide.addImage({ path: path.join(FIG, 'target_balance.png'), ...imageSizingContain(path.join(FIG, 'target_balance.png'), 8.5, 1.0, 4.0, 4.7) });
  slide.addText('Dataset snapshot', { x: 9.55, y: 5.92, w: 2, h: 0.22, fontSize: 13, color: 'CBD5E1', italic: true, margin: 0 });
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

// Slide 2
{
  const slide = pptx.addSlide();
  addBase(slide, 'Problem framing and modeling scope', 'Why this dataset is a strong fit for a course project');
  slide.addText('Business question', { x: 0.6, y: 1.35, w: 3.5, h: 0.28, fontSize: 19, bold: true, color: C.navy, margin: 0 });
  addBulletList(slide, [
    'Predict whether a completed order ends in successful delivery.',
    'Treat cancelled and returned orders as unsuccessful outcomes.',
    'Exclude in-transit and pending rows so the target reflects final business results.'
  ], 0.6, 1.72, 5.3, 1.8, 18);
  slide.addText('Why this setup works', { x: 0.6, y: 3.95, w: 3.6, h: 0.28, fontSize: 19, bold: true, color: C.navy, margin: 0 });
  addBulletList(slide, [
    'Relevant to ecommerce operations and fulfillment planning.',
    'Supports multiple supervised learning algorithms.',
    'Avoids trivial targets such as direct revenue calculation.'
  ], 0.6, 4.3, 5.0, 1.5, 18);
  slide.addShape(pptx.ShapeType.roundRect, { x: 6.2, y: 1.35, w: 6.45, h: 4.45, rectRadius: 0.08, fill: { color: C.white }, line: { color: C.line, pt: 1 } });
  slide.addText('Modeling dataset snapshot', { x: 6.45, y: 1.58, w: 2.8, h: 0.26, fontSize: 19, bold: true, color: C.navy, margin: 0 });
  addMetricCard(slide, 6.45, 2.05, 2.8, 1.0, 'Delivered', summary.delivered_orders.toLocaleString(), C.teal);
  addMetricCard(slide, 9.45, 2.05, 2.8, 1.0, 'Cancelled/returned', summary.unsuccessful_orders.toLocaleString(), C.gold);
  addMetricCard(slide, 6.45, 3.2, 2.8, 1.0, 'Delivery rate', `${(summary.delivery_rate*100).toFixed(1)}%`, C.teal2);
  addMetricCard(slide, 9.45, 3.2, 2.8, 1.0, 'Missing amount', summary.missing_amount.toLocaleString(), C.slate);
  slide.addText('Features used', { x: 6.45, y: 4.28, w: 2.2, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  slide.addText('Fulfilment, service level, category, size, amount, shipping state, B2B flag, month, day, and weekday.', { x: 6.45, y: 4.54, w: 5.7, h: 0.42, fontSize: 15, color: C.slate, margin: 0.02 });
  slide.addText('Leakage controls', { x: 6.45, y: 5.12, w: 2.1, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  slide.addText('Dropped Status, Courier Status, Order ID, and other post-outcome identifiers.', { x: 6.45, y: 5.40, w: 5.7, h: 0.30, fontSize: 15, color: C.slate, margin: 0.02 });
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

// Slide 3
{
  const slide = pptx.addSlide();
  addBase(slide, 'EDA: class balance and time trend', 'The target is moderately imbalanced but still suitable for classification');
  slide.addImage({ path: path.join(FIG, 'monthly_outcomes.png'), ...imageSizingContain(path.join(FIG, 'monthly_outcomes.png'), 0.6, 1.35, 7.7, 4.6) });
  slide.addImage({ path: path.join(FIG, 'target_balance.png'), ...imageSizingContain(path.join(FIG, 'target_balance.png'), 8.55, 1.45, 4.1, 3.4) });
  slide.addText('Key takeaways', { x: 8.7, y: 5.0, w: 2.2, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  addBulletList(slide, [
    'Delivered orders represent 58.5% of completed outcomes.',
    'Completed orders rise through April and May before easing in June.',
    'Outcome counts move together across months, which supports temporal feature engineering.'
  ], 8.55, 5.25, 4.2, 1.35, 16);
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

// Slide 4
{
  const slide = pptx.addSlide();
  addBase(slide, 'EDA: product mix and geography', 'Category and shipping region both show measurable differences in failure rates');
  slide.addImage({ path: path.join(FIG, 'category_summary.png'), ...imageSizingContain(path.join(FIG, 'category_summary.png'), 0.6, 1.35, 6.1, 4.65) });
  slide.addImage({ path: path.join(FIG, 'state_failure_rate.png'), ...imageSizingContain(path.join(FIG, 'state_failure_rate.png'), 6.95, 1.35, 5.7, 4.65) });
  slide.addShape(pptx.ShapeType.roundRect, { x: 0.65, y: 6.02, w: 12.0, h: 0.88, rectRadius: 0.04, fill: { color: 'FFFFFF' }, line: { color: C.line, pt: 1 } });
  slide.addText('Observed patterns: Set and kurta dominate the mix; failure rates vary by state; geography and operations matter more than rare product identifiers.', { x: 0.9, y: 6.2, w: 11.45, h: 0.34, fontSize: 15, color: C.slate, margin: 0.02 });
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

// Slide 5
{
  const slide = pptx.addSlide();
  addBase(slide, 'Methodology and model pipeline', 'Preprocessing differs slightly for linear vs tree-based methods');
  slide.addShape(pptx.ShapeType.roundRect, { x: 0.65, y: 1.4, w: 5.9, h: 4.7, rectRadius: 0.06, fill: { color: C.white }, line: { color: C.line, pt: 1 } });
  slide.addText('Pipeline', { x: 0.95, y: 1.68, w: 1.7, h: 0.22, fontSize: 20, bold: true, color: C.navy, margin: 0 });
  addBulletList(slide, [
    'Filter to completed outcomes only.',
    'Create date-based features: month, day, weekday.',
    'Train/test split: 80% / 20% with stratification.',
    'Use 3-fold cross-validation for hyperparameter tuning.',
    'Compare models on held-out test metrics.'
  ], 0.95, 2.05, 5.1, 2.4, 18);
  slide.addText('Preprocessing choice', { x: 0.95, y: 4.9, w: 2.2, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  slide.addText('• One-hot encoding + scaling for Logistic Regression, Linear SVM, and SGD\n• Ordinal encoding for Decision Tree to keep the feature space compact', { x: 0.95, y: 5.2, w: 5.1, h: 0.65, fontSize: 16, color: C.slate, margin: 0.02 });

  slide.addShape(pptx.ShapeType.roundRect, { x: 6.85, y: 1.4, w: 5.8, h: 4.7, rectRadius: 0.06, fill: { color: C.white }, line: { color: C.line, pt: 1 } });
  slide.addText('Algorithms tuned', { x: 7.15, y: 1.68, w: 2.4, h: 0.22, fontSize: 20, bold: true, color: C.navy, margin: 0 });
  addBulletList(slide, [
    'Logistic Regression',
    'Decision Tree',
    'Linear SVM',
    'SGD Classifier'
  ], 7.15, 2.05, 2.8, 1.5, 18);
  slide.addText('Example hyperparameters', { x: 7.15, y: 3.75, w: 2.8, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  slide.addText('• Logistic/SVM: C and class weighting\n• Decision Tree: max depth and minimum leaf size\n• SGD: alpha and penalty', { x: 7.15, y: 4.05, w: 4.8, h: 1.0, fontSize: 16, color: C.slate, margin: 0.02 });
  slide.addText('Why compare this mix?', { x: 7.15, y: 5.25, w: 2.5, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  slide.addText('It contrasts interpretable linear methods against a flexible non-linear tree baseline.', { x: 7.15, y: 5.55, w: 4.9, h: 0.45, fontSize: 16, color: C.slate, margin: 0.02 });
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

// Slide 6
{
  const slide = pptx.addSlide();
  addBase(slide, 'Comparative analysis', 'Decision Tree delivers the strongest balance across all evaluation metrics');
  slide.addShape(pptx.ShapeType.roundRect, { x: 0.65, y: 1.45, w: 5.7, h: 3.55, rectRadius: 0.05, fill: { color: C.white }, line: { color: C.line, pt: 1 } });
  slide.addText('Model               CV F1  Acc   Prec  Rec   F1    AUC', { x: 0.9, y: 1.72, w: 5.0, h: 0.22, fontFace: 'Courier New', fontSize: 15, bold: true, color: C.white, fill: { color: C.navy }, margin: 0.04 });
  const rowY = [2.15, 2.6, 3.05, 3.5];
  modelCsv.forEach((r, idx) => {
    const bg = idx === 0 ? 'ECFDF5' : 'FFFFFF';
    slide.addShape(pptx.ShapeType.rect, { x: 0.9, y: rowY[idx]-0.05, w: 5.0, h: 0.36, fill: { color: bg }, line: { color: C.line, pt: 0.5 } });
    const modelLabel = (r.model + '               ').slice(0, 19);
    const line = `${modelLabel}${r.cvf1.padEnd(7)}${r.acc.padEnd(6)}${r.prec.padEnd(6)}${r.rec.padEnd(6)}${r.f1.padEnd(6)}${r.auc}`;
    slide.addText(line, { x: 1.0, y: rowY[idx], w: 4.8, h: 0.2, fontFace: 'Courier New', fontSize: 13.5, color: C.navy, margin: 0 });
  });
  slide.addImage({ path: path.join(FIG, 'model_comparison.png'), ...imageSizingContain(path.join(FIG, 'model_comparison.png'), 6.8, 1.45, 5.55, 3.55) });
  slide.addText('Interpretation', { x: 0.75, y: 5.12, w: 1.6, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  addBulletList(slide, [
    'Decision Tree improves test F1 by roughly 0.042 over the linear baselines.',
    'Linear models maximize recall and predict nearly all delivered orders, but precision is lower.',
    'The non-linear tree captures interaction effects between fulfilment, amount, and state.'
  ], 0.7, 5.38, 12.0, 0.9, 15);
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

// Slide 7
{
  const slide = pptx.addSlide();
  addBase(slide, 'Best model diagnostics: Decision Tree', 'Best tuned parameters: max_depth = 12, min_samples_leaf = 10');
  slide.addImage({ path: path.join(FIG, 'best_confusion_matrix.png'), ...imageSizingContain(path.join(FIG, 'best_confusion_matrix.png'), 0.75, 1.5, 5.15, 4.4) });
  slide.addImage({ path: path.join(FIG, 'roc_curves.png'), ...imageSizingContain(path.join(FIG, 'roc_curves.png'), 6.35, 1.5, 6.15, 4.4) });
  addMetricCard(slide, 0.85, 6.0, 2.2, 0.95, 'Accuracy', modelCsv[0].acc, C.teal);
  addMetricCard(slide, 3.2, 6.0, 2.2, 0.95, 'F1-score', modelCsv[0].f1, C.gold);
  addMetricCard(slide, 5.55, 6.0, 2.2, 0.95, 'ROC-AUC', modelCsv[0].auc, C.teal2);
  slide.addText('The confusion matrix shows strong capture of delivered orders, while ROC-AUC above 0.90 confirms good ranking quality.', { x: 8.0, y: 6.12, w: 4.5, h: 0.45, fontSize: 15, color: C.slate, margin: 0.02 });
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

// Slide 8
{
  const slide = pptx.addSlide();
  addBase(slide, 'Feature importance and interpretation', 'Fulfilment and amount are the dominant decision drivers in the best model');
  slide.addImage({ path: path.join(FIG, 'feature_importance.png'), ...imageSizingContain(path.join(FIG, 'feature_importance.png'), 0.65, 1.4, 6.5, 4.9) });
  slide.addShape(pptx.ShapeType.roundRect, { x: 7.45, y: 1.55, w: 5.2, h: 4.55, rectRadius: 0.06, fill: { color: C.white }, line: { color: C.line, pt: 1 } });
  slide.addText('What the model is learning', { x: 7.75, y: 1.85, w: 3.3, h: 0.24, fontSize: 19, bold: true, color: C.navy, margin: 0 });
  addBulletList(slide, [
    'Fulfilment method is the strongest split in the tree, suggesting operational setup matters a lot.',
    'Order amount is the second-largest signal, indicating different risk profiles across price bands.',
    'Calendar timing, category, and shipping state add smaller but still useful refinements.'
  ], 7.75, 2.22, 4.45, 1.95, 17);
  slide.addText('Presentation angle', { x: 7.75, y: 4.6, w: 2.3, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  slide.addText('You can explain that delivery success is not driven by a single product field alone; it is mostly shaped by fulfillment operations plus order value.', { x: 7.75, y: 4.92, w: 4.45, h: 0.9, fontSize: 16, color: C.slate, margin: 0.02 });
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

// Slide 9
{
  const slide = pptx.addSlide();
  addBase(slide, 'GitHub and submission checklist', 'This package already includes the core deliverables required by the rubric');
  slide.addShape(pptx.ShapeType.roundRect, { x: 0.7, y: 1.45, w: 6.0, h: 4.9, rectRadius: 0.06, fill: { color: C.white }, line: { color: C.line, pt: 1 } });
  slide.addText('Included in the package', { x: 1.0, y: 1.75, w: 2.7, h: 0.22, fontSize: 20, bold: true, color: C.navy, margin: 0 });
  addBulletList(slide, [
    'Source code: src/analyze_and_build.py',
    'Notebook: notebooks/amazon_ml_project.ipynb',
    'README and requirements.txt',
    'Figures, CSV results, and summary files',
    'Final presentation deck'
  ], 1.0, 2.15, 5.0, 2.3, 18);
  slide.addText('Before submission', { x: 1.0, y: 5.05, w: 2.1, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  slide.addText('Replace placeholder names, push commit history to GitHub, and make sure each teammate clearly owns at least one algorithm.', { x: 1.0, y: 5.35, w: 5.0, h: 0.7, fontSize: 16, color: C.slate, margin: 0.02 });

  slide.addShape(pptx.ShapeType.roundRect, { x: 7.05, y: 1.45, w: 5.6, h: 4.9, rectRadius: 0.06, fill: { color: C.white }, line: { color: C.line, pt: 1 } });
  slide.addText('Suggested team split', { x: 7.35, y: 1.75, w: 2.4, h: 0.22, fontSize: 20, bold: true, color: C.navy, margin: 0 });
  addBulletList(slide, [
    'Student A: EDA + Logistic Regression',
    'Student B: Decision Tree + comparative analysis',
    'Student C: Linear SVM / SGD + GitHub polish'
  ], 7.35, 2.15, 4.6, 1.8, 18);
  slide.addText('Rubric alignment', { x: 7.35, y: 4.45, w: 2.0, h: 0.22, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  slide.addText('The deck explicitly covers preprocessing, model logic, comparative analysis, individual contribution ideas, and presentation quality.', { x: 7.35, y: 4.75, w: 4.5, h: 0.85, fontSize: 16, color: C.slate, margin: 0.02 });
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

// Slide 10
{
  const slide = pptx.addSlide();
  slide.background = { color: C.navy };
  slide.addText('Conclusion', { x: 0.8, y: 1.1, w: 3.2, h: 0.55, fontFace: 'Aptos Display', fontSize: 30, color: C.white, bold: true, margin: 0 });
  slide.addText('The final recommendation is to present the Decision Tree as the best model because it achieved the top F1-score and ROC-AUC while remaining easy to explain.', { x: 0.8, y: 2.0, w: 7.2, h: 1.0, fontSize: 20, color: 'E2E8F0', margin: 0.02 });
  slide.addText('Challenges to mention', { x: 0.8, y: 3.55, w: 2.5, h: 0.24, fontSize: 18, bold: true, color: 'D1FAE5', margin: 0 });
  addBulletList(slide, [
    'Many rows were unresolved and had to be excluded from the supervised target.',
    'Some features had missing values and needed imputation.',
    'Linear baselines were strong on recall but weaker on precision.'
  ], 0.8, 3.92, 6.4, 1.65, 18, 'E2E8F0');
  slide.addImage({ path: path.join(FIG, 'model_comparison.png'), ...imageSizingContain(path.join(FIG, 'model_comparison.png'), 8.1, 1.2, 4.6, 4.0) });
  addMetricCard(slide, 8.6, 5.5, 1.8, 0.95, 'Best model', summary.best_model, C.gold);
  addMetricCard(slide, 10.55, 5.5, 1.8, 0.95, 'F1-score', modelCsv[0].f1, C.teal2);
  warnIfSlideHasOverlaps(slide, pptx); warnIfSlideElementsOutOfBounds(slide, pptx);
}

pptx.writeFile({ fileName: path.join(ROOT, 'Amazon_Sale_Report_Final_Presentation.pptx') });
