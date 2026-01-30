// Global variables
let rawData = [];
let processedData = {
    X_train: [],
    X_test: [],
    y_train: [],
    y_test: [],
    featureNames: [],
    scaler: null
};
let baselineModel = null;
let randomForestModel = null;
let modelResults = {
    baseline: null,
    randomForest: null
};

// Utility Functions
function seededRandom(seed) {
    let state = seed;
    return function() {
        state = (state * 9301 + 49297) % 233280;
        return state / 233280;
    };
}

function shuffleArray(array, seed) {
    const arr = [...array];
    let m = arr.length, t, i;
    const random = seededRandom(seed);
    
    while (m) {
        i = Math.floor(random() * m--);
        t = arr[m];
        arr[m] = arr[i];
        arr[i] = t;
    }
    return arr;
}

function standardScale(data) {
    const n = data.length;
    if (n === 0) return { scaled: [], mean: 0, std: 1 };
    
    const mean = data.reduce((sum, val) => sum + val, 0) / n;
    const variance = data.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / n;
    const std = Math.sqrt(variance) || 1;
    
    const scaled = data.map(val => (val - mean) / std);
    return { scaled, mean, std };
}

// Logistic Regression Class
class LogisticRegression {
    constructor(maxIter = 1000, learningRate = 0.01, classWeight = 'none') {
        this.maxIter = maxIter;
        this.learningRate = learningRate;
        this.classWeight = classWeight;
        this.weights = null;
        this.bias = 0;
    }

    sigmoid(z) {
        return z.map(val => 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, val)))));
    }

    fit(X, y) {
        const n = X.length;
        const m = X[0].length;
        
        // Initialize weights
        this.weights = new Array(m).fill(0);
        this.bias = 0;
        
        // Calculate class weights
        let weight0 = 1, weight1 = 1;
        if (this.classWeight === 'balanced') {
            const count0 = y.filter(label => label === 0).length;
            const count1 = y.filter(label => label === 1).length;
            weight0 = n / (2 * count0);
            weight1 = n / (2 * count1);
        }
        
        // Gradient descent
        for (let iter = 0; iter < this.maxIter; iter++) {
            // Forward pass
            const z = X.map(row => {
                let sum = this.bias;
                for (let j = 0; j < m; j++) {
                    sum += row[j] * this.weights[j];
                }
                return sum;
            });
            
            const predictions = this.sigmoid(z);
            
            // Compute gradients
            const dw = new Array(m).fill(0);
            let db = 0;
            
            for (let i = 0; i < n; i++) {
                const error = predictions[i] - y[i];
                const weight = y[i] === 1 ? weight1 : weight0;
                
                for (let j = 0; j < m; j++) {
                    dw[j] += error * X[i][j] * weight;
                }
                db += error * weight;
            }
            
            // Update weights
            for (let j = 0; j < m; j++) {
                this.weights[j] -= (this.learningRate / n) * dw[j];
            }
            this.bias -= (this.learningRate / n) * db;
        }
    }

    predict(X) {
        const z = X.map(row => {
            let sum = this.bias;
            for (let j = 0; j < this.weights.length; j++) {
                sum += row[j] * this.weights[j];
            }
            return sum;
        });
        
        const probabilities = this.sigmoid(z);
        return probabilities.map(p => p >= 0.5 ? 1 : 0);
    }

    predictProba(X) {
        const z = X.map(row => {
            let sum = this.bias;
            for (let j = 0; j < this.weights.length; j++) {
                sum += row[j] * this.weights[j];
            }
            return sum;
        });
        
        return this.sigmoid(z);
    }
}

// Decision Tree for Random Forest
class DecisionTree {
    constructor(maxDepth = 10, minSamplesSplit = 10, minSamplesLeaf = 4, maxFeatures = 'sqrt') {
        this.maxDepth = maxDepth;
        this.minSamplesSplit = minSamplesSplit;
        this.minSamplesLeaf = minSamplesLeaf;
        this.maxFeatures = maxFeatures;
        this.tree = null;
    }

    calculateGini(y) {
        const counts = {};
        y.forEach(label => counts[label] = (counts[label] || 0) + 1);
        let gini = 1.0;
        const total = y.length;
        for (let count of Object.values(counts)) {
            const prob = count / total;
            gini -= prob * prob;
        }
        return gini;
    }

    getMaxFeatures(totalFeatures) {
        if (this.maxFeatures === 'sqrt') {
            return Math.floor(Math.sqrt(totalFeatures));
        } else if (this.maxFeatures === 'log2') {
            return Math.floor(Math.log2(totalFeatures));
        } else {
            return totalFeatures;
        }
    }

    findBestSplit(X, y, featureIndices) {
        let bestGain = -Infinity;
        let bestFeature = null;
        let bestThreshold = null;

        const parentImpurity = this.calculateGini(y);

        for (let featureIdx of featureIndices) {
            const values = X.map(row => row[featureIdx]);
            const uniqueValues = [...new Set(values)].sort((a, b) => a - b);

            for (let i = 0; i < uniqueValues.length - 1; i++) {
                const threshold = (uniqueValues[i] + uniqueValues[i + 1]) / 2;
                
                const leftIndices = [];
                const rightIndices = [];
                
                X.forEach((row, idx) => {
                    if (row[featureIdx] <= threshold) {
                        leftIndices.push(idx);
                    } else {
                        rightIndices.push(idx);
                    }
                });

                if (leftIndices.length < this.minSamplesLeaf || 
                    rightIndices.length < this.minSamplesLeaf) {
                    continue;
                }

                const leftY = leftIndices.map(idx => y[idx]);
                const rightY = rightIndices.map(idx => y[idx]);

                const leftImpurity = this.calculateGini(leftY);
                const rightImpurity = this.calculateGini(rightY);

                const n = y.length;
                const nLeft = leftY.length;
                const nRight = rightY.length;

                const gain = parentImpurity - (nLeft / n * leftImpurity + nRight / n * rightImpurity);

                if (gain > bestGain) {
                    bestGain = gain;
                    bestFeature = featureIdx;
                    bestThreshold = threshold;
                }
            }
        }

        return { feature: bestFeature, threshold: bestThreshold, gain: bestGain };
    }

    getMajorityClass(y) {
        const counts = {};
        y.forEach(label => counts[label] = (counts[label] || 0) + 1);
        return Object.keys(counts).reduce((a, b) => counts[a] > counts[b] ? a : b);
    }

    buildTree(X, y, depth = 0, sampleIndices = null) {
        if (sampleIndices === null) {
            sampleIndices = Array.from({length: X.length}, (_, i) => i);
        }

        const currentX = sampleIndices.map(idx => X[idx]);
        const currentY = sampleIndices.map(idx => y[idx]);

        const numSamples = currentY.length;
        const numClasses = new Set(currentY).size;

        // Stopping criteria
        if (depth >= this.maxDepth || 
            numClasses === 1 || 
            numSamples < this.minSamplesSplit) {
            return {
                type: 'leaf',
                value: parseInt(this.getMajorityClass(currentY)),
                samples: numSamples
            };
        }

        // Random feature selection
        const totalFeatures = X[0].length;
        const maxFeaturesToConsider = this.getMaxFeatures(totalFeatures);
        const allFeatures = Array.from({length: totalFeatures}, (_, i) => i);
        const selectedFeatures = [];
        
        for (let i = 0; i < maxFeaturesToConsider && i < totalFeatures; i++) {
            const randomIdx = Math.floor(Math.random() * allFeatures.length);
            selectedFeatures.push(allFeatures[randomIdx]);
            allFeatures.splice(randomIdx, 1);
        }

        const { feature, threshold } = this.findBestSplit(currentX, currentY, selectedFeatures);

        if (feature === null) {
            return {
                type: 'leaf',
                value: parseInt(this.getMajorityClass(currentY)),
                samples: numSamples
            };
        }

        const leftIndices = [];
        const rightIndices = [];
        
        sampleIndices.forEach(idx => {
            if (X[idx][feature] <= threshold) {
                leftIndices.push(idx);
            } else {
                rightIndices.push(idx);
            }
        });

        return {
            type: 'node',
            feature: feature,
            threshold: threshold,
            samples: numSamples,
            left: this.buildTree(X, y, depth + 1, leftIndices),
            right: this.buildTree(X, y, depth + 1, rightIndices)
        };
    }

    fit(X, y) {
        this.tree = this.buildTree(X, y);
    }

    predictSample(x, node = this.tree) {
        if (node.type === 'leaf') {
            return node.value;
        }

        if (x[node.feature] <= node.threshold) {
            return this.predictSample(x, node.left);
        } else {
            return this.predictSample(x, node.right);
        }
    }

    predict(X) {
        return X.map(x => this.predictSample(x));
    }
}

// Random Forest Class
class RandomForestClassifier {
    constructor(nEstimators = 100, maxDepth = 15, minSamplesSplit = 10, 
                minSamplesLeaf = 4, maxFeatures = 'sqrt', classWeight = 'none') {
        this.nEstimators = nEstimators;
        this.maxDepth = maxDepth;
        this.minSamplesSplit = minSamplesSplit;
        this.minSamplesLeaf = minSamplesLeaf;
        this.maxFeatures = maxFeatures;
        this.classWeight = classWeight;
        this.trees = [];
        this.featureImportances = null;
    }

    bootstrapSample(X, y) {
        const n = X.length;
        const indices = [];
        
        // Calculate sample weights for imbalanced data
        let sampleWeights = new Array(n).fill(1);
        if (this.classWeight === 'balanced' || this.classWeight === 'balanced_subsample') {
            const count0 = y.filter(label => label === 0).length;
            const count1 = y.filter(label => label === 1).length;
            const weight0 = n / (2 * count0);
            const weight1 = n / (2 * count1);
            
            sampleWeights = y.map(label => label === 1 ? weight1 : weight0);
        }
        
        // Weighted bootstrap sampling
        const totalWeight = sampleWeights.reduce((a, b) => a + b, 0);
        const normalizedWeights = sampleWeights.map(w => w / totalWeight);
        
        for (let i = 0; i < n; i++) {
            let rand = Math.random();
            let cumSum = 0;
            for (let j = 0; j < n; j++) {
                cumSum += normalizedWeights[j];
                if (rand <= cumSum) {
                    indices.push(j);
                    break;
                }
            }
        }
        
        const bootstrapX = indices.map(idx => X[idx]);
        const bootstrapY = indices.map(idx => y[idx]);
        
        return { X: bootstrapX, y: bootstrapY };
    }

    fit(X, y, onProgress = null) {
        this.trees = [];
        
        for (let i = 0; i < this.nEstimators; i++) {
            const { X: bootX, y: bootY } = this.bootstrapSample(X, y);
            
            const tree = new DecisionTree(
                this.maxDepth,
                this.minSamplesSplit,
                this.minSamplesLeaf,
                this.maxFeatures
            );
            
            tree.fit(bootX, bootY);
            this.trees.push(tree);
            
            if (onProgress) {
                onProgress((i + 1) / this.nEstimators * 100);
            }
        }
        
        this.calculateFeatureImportances(X, y);
    }

    predict(X) {
        const predictions = this.trees.map(tree => tree.predict(X));
        
        return X.map((_, sampleIdx) => {
            const votes = predictions.map(pred => pred[sampleIdx]);
            const count0 = votes.filter(v => v === 0).length;
            const count1 = votes.filter(v => v === 1).length;
            return count1 > count0 ? 1 : 0;
        });
    }

    predictProba(X) {
        const predictions = this.trees.map(tree => tree.predict(X));
        
        return X.map((_, sampleIdx) => {
            const votes = predictions.map(pred => pred[sampleIdx]);
            const count1 = votes.filter(v => v === 1).length;
            return count1 / this.nEstimators;
        });
    }

    calculateFeatureImportances(X, y) {
        const numFeatures = X[0].length;
        const importances = new Array(numFeatures).fill(0);
        
        // Simple importance based on feature usage frequency across trees
        this.trees.forEach(tree => {
            const traverse = (node) => {
                if (node.type === 'leaf') return;
                importances[node.feature] += node.samples;
                traverse(node.left);
                traverse(node.right);
            };
            traverse(tree.tree);
        });
        
        const total = importances.reduce((a, b) => a + b, 0);
        this.featureImportances = importances.map(imp => total > 0 ? imp / total : 0);
    }
}

// SMOTE Implementation
class SMOTE {
    constructor(k = 5, samplingStrategy = 1.0) {
        this.k = k;
        this.samplingStrategy = samplingStrategy;
    }

    euclideanDistance(a, b) {
        let sum = 0;
        for (let i = 0; i < a.length; i++) {
            sum += Math.pow(a[i] - b[i], 2);
        }
        return Math.sqrt(sum);
    }

    findKNearestNeighbors(sample, minoritySamples, k) {
        const distances = minoritySamples.map((neighbor, idx) => ({
            distance: this.euclideanDistance(sample, neighbor),
            index: idx
        }));
        
        distances.sort((a, b) => a.distance - b.distance);
        return distances.slice(0, k);
    }

    fit_resample(X, y) {
        const minorityClass = 1;
        const majorityClass = 0;
        
        const minorityIndices = [];
        const majorityIndices = [];
        
        y.forEach((label, idx) => {
            if (label === minorityClass) {
                minorityIndices.push(idx);
            } else {
                majorityIndices.push(idx);
            }
        });
        
        const minoritySamples = minorityIndices.map(idx => X[idx]);
        const numToGenerate = Math.floor((majorityIndices.length - minorityIndices.length) * this.samplingStrategy);
        
        const syntheticSamples = [];
        
        for (let i = 0; i < numToGenerate; i++) {
            const randomIdx = Math.floor(Math.random() * minoritySamples.length);
            const sample = minoritySamples[randomIdx];
            
            const neighbors = this.findKNearestNeighbors(sample, minoritySamples, this.k);
            const randomNeighbor = neighbors[Math.floor(Math.random() * neighbors.length)];
            const neighbor = minoritySamples[randomNeighbor.index];
            
            const lambda = Math.random();
            const syntheticSample = sample.map((val, idx) => 
                val + lambda * (neighbor[idx] - val)
            );
            
            syntheticSamples.push(syntheticSample);
        }
        
        const resampledX = [...X, ...syntheticSamples];
        const resampledY = [...y, ...new Array(syntheticSamples.length).fill(minorityClass)];
        
        return { X: resampledX, y: resampledY };
    }
}

// Evaluation Metrics
function calculateMetrics(yTrue, yPred) {
    let tp = 0, fp = 0, fn = 0, tn = 0;
    
    for (let i = 0; i < yTrue.length; i++) {
        if (yTrue[i] === 1 && yPred[i] === 1) tp++;
        else if (yTrue[i] === 0 && yPred[i] === 1) fp++;
        else if (yTrue[i] === 1 && yPred[i] === 0) fn++;
        else tn++;
    }
    
    const accuracy = (tp + tn) / (tp + tn + fp + fn);
    const precision = tp / (tp + fp) || 0;
    const recall = tp / (tp + fn) || 0;
    const f1 = 2 * (precision * recall) / (precision + recall) || 0;
    const specificity = tn / (tn + fp) || 0;
    
    return {
        accuracy,
        precision,
        recall,
        f1,
        specificity,
        tp, fp, fn, tn,
        confusionMatrix: [[tn, fp], [fn, tp]]
    };
}

// Tab Navigation
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        const tabName = btn.dataset.tab;
        
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
        
        btn.classList.add('active');
        document.getElementById(tabName).classList.add('active');
    });
});

// Range input updates
['testSize', 'nEstimators', 'rfMaxDepth', 'rfMinSamplesSplit', 'rfMinSamplesLeaf'].forEach(id => {
    const input = document.getElementById(id);
    if (input) {
        const valueSpan = document.getElementById(id + 'Value');
        input.addEventListener('input', (e) => {
            let value = e.target.value;
            if (id === 'testSize') value += '%';
            if (valueSpan) valueSpan.textContent = value;
        });
    }
});

// File Upload
document.getElementById('fileInput').addEventListener('change', handleFileUpload);

function handleFileUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = function(e) {
        const text = e.target.result;
        parseCSV(text);
    };
    reader.readAsText(file);
}

// Sample Data Loading
document.getElementById('loadSampleBtn').addEventListener('click', loadSampleData);

function loadSampleData() {
    // Generate synthetic credit card fraud data
    const numSamples = 1000;
    const fraudRatio = 0.02; // 2% fraud
    const numFraud = Math.floor(numSamples * fraudRatio);
    const numLegit = numSamples - numFraud;
    
    rawData = [];
    
    // Generate legitimate transactions
    for (let i = 0; i < numLegit; i++) {
        const sample = {
            Time: Math.floor(Math.random() * 172800),
            Amount: Math.random() * 100 + 10,
            Class: 0
        };
        
        // Add V1-V10 features (simulated PCA components)
        for (let j = 1; j <= 10; j++) {
            sample[`V${j}`] = (Math.random() - 0.5) * 2;
        }
        
        rawData.push(sample);
    }
    
    // Generate fraudulent transactions
    for (let i = 0; i < numFraud; i++) {
        const sample = {
            Time: Math.floor(Math.random() * 172800),
            Amount: Math.random() * 500 + 100, // Higher amounts
            Class: 1
        };
        
        // Add V1-V10 features with different distribution
        for (let j = 1; j <= 10; j++) {
            sample[`V${j}`] = (Math.random() - 0.3) * 3;
        }
        
        rawData.push(sample);
    }
    
    // Shuffle data
    rawData = shuffleArray(rawData, 42);
    
    displayDataPreview();
    showExploration();
    
    document.getElementById('uploadStatus').innerHTML = 
        '<div class="status-message success">✓ Sample fraud data loaded successfully!</div>';
}

function parseCSV(text) {
    const lines = text.trim().split('\n');
    const headers = lines[0].split(',');
    
    rawData = lines.slice(1).map(line => {
        const values = line.split(',');
        const row = {};
        headers.forEach((header, i) => {
            row[header.trim()] = values[i] ? parseFloat(values[i]) || values[i] : 0;
        });
        return row;
    });

    displayDataPreview();
    showExploration();
    
    document.getElementById('uploadStatus').innerHTML = 
        '<div class="status-message success">✓ Data loaded successfully!</div>';
}

function displayDataPreview() {
    const preview = document.getElementById('dataPreview');
    if (rawData.length === 0) {
        preview.innerHTML = '<p class="info-text">No data loaded</p>';
        return;
    }

    const headers = Object.keys(rawData[0]);
    const displayRows = rawData.slice(0, 10);

    let html = '<table><thead><tr>';
    headers.forEach(header => {
        html += `<th>${header}</th>`;
    });
    html += '</tr></thead><tbody>';

    displayRows.forEach(row => {
        html += '<tr>';
        headers.forEach(header => {
            const value = row[header];
            html += `<td>${typeof value === 'number' ? value.toFixed(4) : value}</td>`;
        });
        html += '</tr>';
    });

    html += '</tbody></table>';
    preview.innerHTML = html;
}

function showExploration() {
    // Calculate statistics
    const fraudCount = rawData.filter(row => row.Class === 1).length;
    const legitCount = rawData.filter(row => row.Class === 0).length;
    const totalCount = rawData.length;
    const fraudPercentage = (fraudCount / totalCount * 100).toFixed(2);
    const imbalanceRatio = (legitCount / fraudCount).toFixed(1);
    
    const amounts = rawData.map(row => row.Amount);
    const avgAmount = amounts.reduce((a, b) => a + b, 0) / amounts.length;
    
    // Display stats
    const statsHTML = `
        <div class="stat-card">
            <h4>Total Transactions</h4>
            <div class="value">${totalCount}</div>
        </div>
        <div class="stat-card">
            <h4>Legitimate</h4>
            <div class="value">${legitCount}</div>
            <div class="label">${((legitCount/totalCount)*100).toFixed(1)}%</div>
        </div>
        <div class="stat-card fraud">
            <h4>Fraudulent</h4>
            <div class="value">${fraudCount}</div>
            <div class="label">${fraudPercentage}%</div>
        </div>
        <div class="stat-card">
            <h4>Imbalance Ratio</h4>
            <div class="value">${imbalanceRatio}:1</div>
            <div class="label">Legit:Fraud</div>
        </div>
        <div class="stat-card">
            <h4>Avg Amount</h4>
            <div class="value">$${avgAmount.toFixed(2)}</div>
        </div>
    `;
    
    document.getElementById('dataStats').innerHTML = statsHTML;
    
    // Display imbalance info
    document.getElementById('imbalanceInfo').innerHTML = `
        <strong>Class Imbalance:</strong> ${fraudPercentage}% fraud (${fraudCount} transactions)<br>
        <strong>Ratio:</strong> 1 fraud per ${imbalanceRatio} legitimate transactions
    `;
    
    // Draw charts
    drawClassDistribution(legitCount, fraudCount);
    drawAmountDistribution();
}

function drawClassDistribution(legit, fraud) {
    const canvas = document.getElementById('classDistChart');
    const ctx = canvas.getContext('2d');
    
    canvas.width = 400;
    canvas.height = 300;
    
    const total = legit + fraud;
    const legitAngle = (legit / total) * 2 * Math.PI;
    
    const centerX = 200;
    const centerY = 150;
    const radius = 100;
    
    // Draw pie chart
    ctx.fillStyle = '#10b981';
    ctx.beginPath();
    ctx.moveTo(centerX, centerY);
    ctx.arc(centerX, centerY, radius, 0, legitAngle);
    ctx.closePath();
    ctx.fill();
    
    ctx.fillStyle = '#ef4444';
    ctx.beginPath();
    ctx.moveTo(centerX, centerY);
    ctx.arc(centerX, centerY, radius, legitAngle, 2 * Math.PI);
    ctx.closePath();
    ctx.fill();
    
    // Labels
    ctx.fillStyle = '#1f2937';
    ctx.font = 'bold 14px Arial';
    ctx.fillText(`Legitimate: ${((legit/total)*100).toFixed(1)}%`, 20, 30);
    ctx.fillText(`Fraudulent: ${((fraud/total)*100).toFixed(1)}%`, 20, 50);
}

function drawAmountDistribution() {
    const canvas = document.getElementById('amountDistChart');
    const ctx = canvas.getContext('2d');
    
    canvas.width = 400;
    canvas.height = 300;
    
    const fraudAmounts = rawData.filter(r => r.Class === 1).map(r => r.Amount);
    const legitAmounts = rawData.filter(r => r.Class === 0).map(r => r.Amount);
    
    const avgFraud = fraudAmounts.reduce((a, b) => a + b, 0) / fraudAmounts.length || 0;
    const avgLegit = legitAmounts.reduce((a, b) => a + b, 0) / legitAmounts.length || 0;
    
    const maxAmount = Math.max(avgFraud, avgLegit);
    const barWidth = 100;
    const barSpacing = 100;
    
    // Draw bars
    const legitHeight = (avgLegit / maxAmount) * 200;
    const fraudHeight = (avgFraud / maxAmount) * 200;
    
    ctx.fillStyle = '#10b981';
    ctx.fillRect(50, 250 - legitHeight, barWidth, legitHeight);
    
    ctx.fillStyle = '#ef4444';
    ctx.fillRect(50 + barWidth + barSpacing, 250 - fraudHeight, barWidth, fraudHeight);
    
    // Labels
    ctx.fillStyle = '#1f2937';
    ctx.font = 'bold 12px Arial';
    ctx.textAlign = 'center';
    ctx.fillText('Legitimate', 100, 280);
    ctx.fillText('Fraudulent', 300, 280);
    ctx.fillText(`$${avgLegit.toFixed(2)}`, 100, 240 - legitHeight);
    ctx.fillText(`$${avgFraud.toFixed(2)}`, 300, 240 - fraudHeight);
}

// Proceed to Preprocessing
document.getElementById('proceedToPreprocessBtn').addEventListener('click', () => {
    document.querySelector('[data-tab="preprocessing"]').click();
});

// Preprocessing
document.getElementById('preprocessBtn').addEventListener('click', preprocessData);

function preprocessData() {
    if (rawData.length === 0) {
        alert('Please load data first!');
        return;
    }

    const resultsDiv = document.getElementById('preprocessingResults');
    resultsDiv.innerHTML = '<p>Processing data...</p>';

    setTimeout(() => {
        const testSize = parseInt(document.getElementById('testSize').value) / 100;
        const randomState = parseInt(document.getElementById('randomState').value);
        const useStratified = document.getElementById('useStratified').checked;
        const scaleFeatures = document.getElementById('scaleFeatures').checked;
        const imbalanceMethod = document.getElementById('imbalanceMethod').value;

        // Separate features and target
        const headers = Object.keys(rawData[0]);
        const featureColumns = headers.filter(h => h !== 'Class');
        processedData.featureNames = featureColumns;

        let data = rawData.map(row => {
            const features = featureColumns.map(col => parseFloat(row[col]) || 0);
            return { features, label: row.Class };
        });

        // Scale Amount if needed
        if (scaleFeatures) {
            const amountIdx = featureColumns.indexOf('Amount');
            if (amountIdx !== -1) {
                const amounts = data.map(d => d.features[amountIdx]);
                const { scaled, mean, std } = standardScale(amounts);
                data.forEach((d, i) => d.features[amountIdx] = scaled[i]);
                processedData.scaler = { mean, std };
            }
        }

        // Stratified split
        let trainData, testData;
        
        if (useStratified) {
            const fraud = data.filter(d => d.label === 1);
            const legit = data.filter(d => d.label === 0);
            
            const fraudSplit = Math.floor(fraud.length * (1 - testSize));
            const legitSplit = Math.floor(legit.length * (1 - testSize));
            
            const shuffledFraud = shuffleArray(fraud, randomState);
            const shuffledLegit = shuffleArray(legit, randomState + 1);
            
            trainData = [
                ...shuffledFraud.slice(0, fraudSplit),
                ...shuffledLegit.slice(0, legitSplit)
            ];
            testData = [
                ...shuffledFraud.slice(fraudSplit),
                ...shuffledLegit.slice(legitSplit)
            ];
        } else {
            const shuffled = shuffleArray(data, randomState);
            const splitIdx = Math.floor(shuffled.length * (1 - testSize));
            trainData = shuffled.slice(0, splitIdx);
            testData = shuffled.slice(splitIdx);
        }

        // Apply resampling if needed
        if (imbalanceMethod !== 'none') {
            trainData = applyResampling(trainData, imbalanceMethod);
        }

        // Shuffle training data
        trainData = shuffleArray(trainData, randomState + 2);

        processedData.X_train = trainData.map(d => d.features);
        processedData.y_train = trainData.map(d => d.label);
        processedData.X_test = testData.map(d => d.features);
        processedData.y_test = testData.map(d => d.label);

        displayPreprocessingResults();
    }, 500);
}

function applyResampling(data, method) {
    const fraud = data.filter(d => d.label === 1);
    const legit = data.filter(d => d.label === 0);
    
    if (method === 'undersample') {
        const sampledLegit = shuffleArray(legit, 42).slice(0, fraud.length);
        return [...fraud, ...sampledLegit];
    } else if (method === 'oversample') {
        const oversampledFraud = [];
        while (oversampledFraud.length < legit.length) {
            oversampledFraud.push(...fraud);
        }
        return [...oversampledFraud.slice(0, legit.length), ...legit];
    } else if (method === 'smote') {
        const X = data.map(d => d.features);
        const y = data.map(d => d.label);
        const smote = new SMOTE(5, 0.5);
        const { X: resampledX, y: resampledY } = smote.fit_resample(X, y);
        return resampledX.map((features, i) => ({ features, label: resampledY[i] }));
    }
    
    return data;
}

function displayPreprocessingResults() {
    const trainFraud = processedData.y_train.filter(y => y === 1).length;
    const trainLegit = processedData.y_train.filter(y => y === 0).length;
    const testFraud = processedData.y_test.filter(y => y === 1).length;
    const testLegit = processedData.y_test.filter(y => y === 0).length;
    
    const html = `
        <div class="alert-box success">
            <strong>✓ Preprocessing Complete!</strong>
        </div>
        <div class="stat-card">
            <h4>Training Set</h4>
            <div class="value">${processedData.X_train.length}</div>
            <div class="label">Fraud: ${trainFraud} | Legit: ${trainLegit}</div>
            <div class="label">Fraud Ratio: ${(trainFraud/(trainFraud+trainLegit)*100).toFixed(2)}%</div>
        </div>
        <div class="stat-card">
            <h4>Test Set</h4>
            <div class="value">${processedData.X_test.length}</div>
            <div class="label">Fraud: ${testFraud} | Legit: ${testLegit}</div>
            <div class="label">Fraud Ratio: ${(testFraud/(testFraud+testLegit)*100).toFixed(2)}%</div>
        </div>
        <div class="alert-box info">
            <strong>Ready for Model Training!</strong> Proceed to Baseline Model tab.
        </div>
    `;
    
    document.getElementById('preprocessingResults').innerHTML = html;
}

// Train Baseline Model
document.getElementById('trainBaselineBtn').addEventListener('click', trainBaseline);

function trainBaseline() {
    if (processedData.X_train.length === 0) {
        alert('Please preprocess data first!');
        return;
    }

    const progressDiv = document.getElementById('baselineProgress');
    progressDiv.innerHTML = '<p>Training Logistic Regression...</p><div class="progress-bar"><div class="progress-fill" style="width: 0%"></div></div>';

    setTimeout(() => {
        const maxIter = parseInt(document.getElementById('baselineMaxIter').value);
        const classWeight = document.getElementById('baselineClassWeight').value;

        baselineModel = new LogisticRegression(maxIter, 0.01, classWeight);
        
        // Simulate progress
        let progress = 0;
        const interval = setInterval(() => {
            progress += 10;
            document.querySelector('#baselineProgress .progress-fill').style.width = progress + '%';
            if (progress >= 100) clearInterval(interval);
        }, 100);

        baselineModel.fit(processedData.X_train, processedData.y_train);

        const trainPred = baselineModel.predict(processedData.X_train);
        const testPred = baselineModel.predict(processedData.X_test);

        const trainMetrics = calculateMetrics(processedData.y_train, trainPred);
        const testMetrics = calculateMetrics(processedData.y_test, testPred);

        modelResults.baseline = { trainMetrics, testMetrics, predictions: testPred };

        displayBaselineResults(trainMetrics, testMetrics);
    }, 1000);
}

function displayBaselineResults(trainMetrics, testMetrics) {
    const resultsHTML = `
        <div class="alert-box success">
            <strong>✓ Baseline Model Trained!</strong>
        </div>
        <h4>Training Performance</h4>
        <p>Accuracy: ${(trainMetrics.accuracy * 100).toFixed(2)}% | 
           Precision: ${(trainMetrics.precision * 100).toFixed(2)}% | 
           Recall: ${(trainMetrics.recall * 100).toFixed(2)}% | 
           F1: ${(trainMetrics.f1 * 100).toFixed(2)}%</p>
        <h4>Test Performance</h4>
        <p>Accuracy: ${(testMetrics.accuracy * 100).toFixed(2)}% | 
           Precision: ${(testMetrics.precision * 100).toFixed(2)}% | 
           Recall: ${(testMetrics.recall * 100).toFixed(2)}% | 
           F1: ${(testMetrics.f1 * 100).toFixed(2)}%</p>
    `;
    
    document.getElementById('baselineResults').innerHTML = resultsHTML;

    const metricsHTML = `
        <div class="metric-card">
            <h4>Accuracy</h4>
            <div class="value">${(testMetrics.accuracy * 100).toFixed(1)}%</div>
        </div>
        <div class="metric-card">
            <h4>Precision</h4>
            <div class="value">${(testMetrics.precision * 100).toFixed(1)}%</div>
        </div>
        <div class="metric-card">
            <h4>Recall</h4>
            <div class="value">${(testMetrics.recall * 100).toFixed(1)}%</div>
        </div>
        <div class="metric-card">
            <h4>F1-Score</h4>
            <div class="value">${(testMetrics.f1 * 100).toFixed(1)}%</div>
        </div>
    `;
    
    document.getElementById('baselineMetrics').innerHTML = metricsHTML;
}

// Train Random Forest
document.getElementById('trainRFBtn').addEventListener('click', trainRandomForest);

function trainRandomForest() {
    if (processedData.X_train.length === 0) {
        alert('Please preprocess data first!');
        return;
    }

    const progressDiv = document.getElementById('rfProgress');
    progressDiv.innerHTML = '<p>Training Random Forest...</p><div class="progress-bar"><div class="progress-fill" style="width: 0%"></div></div>';

    setTimeout(() => {
        const nEstimators = parseInt(document.getElementById('nEstimators').value);
        const maxDepth = parseInt(document.getElementById('rfMaxDepth').value);
        const minSamplesSplit = parseInt(document.getElementById('rfMinSamplesSplit').value);
        const minSamplesLeaf = parseInt(document.getElementById('rfMinSamplesLeaf').value);
        const maxFeatures = document.getElementById('rfMaxFeatures').value;
        const classWeight = document.getElementById('rfClassWeight').value;

        randomForestModel = new RandomForestClassifier(
            nEstimators, maxDepth, minSamplesSplit, minSamplesLeaf, maxFeatures, classWeight
        );

        randomForestModel.fit(processedData.X_train, processedData.y_train, (progress) => {
            document.querySelector('#rfProgress .progress-fill').style.width = progress + '%';
        });

        const trainPred = randomForestModel.predict(processedData.X_train);
        const testPred = randomForestModel.predict(processedData.X_test);

        const trainMetrics = calculateMetrics(processedData.y_train, trainPred);
        const testMetrics = calculateMetrics(processedData.y_test, testPred);

        modelResults.randomForest = { trainMetrics, testMetrics, predictions: testPred };

        displayRFResults(trainMetrics, testMetrics);
        updateComparison();
        displayFeatureImportance();
    }, 1000);
}

function displayRFResults(trainMetrics, testMetrics) {
    const resultsHTML = `
        <div class="alert-box success">
            <strong>✓ Random Forest Trained with ${randomForestModel.nEstimators} trees!</strong>
        </div>
        <h4>Training Performance</h4>
        <p>Accuracy: ${(trainMetrics.accuracy * 100).toFixed(2)}% | 
           Precision: ${(trainMetrics.precision * 100).toFixed(2)}% | 
           Recall: ${(trainMetrics.recall * 100).toFixed(2)}% | 
           F1: ${(trainMetrics.f1 * 100).toFixed(2)}%</p>
        <h4>Test Performance</h4>
        <p>Accuracy: ${(testMetrics.accuracy * 100).toFixed(2)}% | 
           Precision: ${(testMetrics.precision * 100).toFixed(2)}% | 
           Recall: ${(testMetrics.recall * 100).toFixed(2)}% | 
           F1: ${(testMetrics.f1 * 100).toFixed(2)}%</p>
    `;
    
    document.getElementById('rfResults').innerHTML = resultsHTML;

    const metricsHTML = `
        <div class="metric-card">
            <h4>Accuracy</h4>
            <div class="value">${(testMetrics.accuracy * 100).toFixed(1)}%</div>
        </div>
        <div class="metric-card">
            <h4>Precision</h4>
            <div class="value">${(testMetrics.precision * 100).toFixed(1)}%</div>
        </div>
        <div class="metric-card">
            <h4>Recall</h4>
            <div class="value">${(testMetrics.recall * 100).toFixed(1)}%</div>
        </div>
        <div class="metric-card">
            <h4>F1-Score</h4>
            <div class="value">${(testMetrics.f1 * 100).toFixed(1)}%</div>
        </div>
    `;
    
    document.getElementById('rfMetrics').innerHTML = metricsHTML;
}

// Model Comparison
function updateComparison() {
    if (!modelResults.baseline || !modelResults.randomForest) return;

    const base = modelResults.baseline.testMetrics;
    const rf = modelResults.randomForest.testMetrics;

    const html = `
        <div class="comparison-card">
            <h3>Logistic Regression</h3>
            <p><strong>F1-Score:</strong> ${(base.f1 * 100).toFixed(2)}%</p>
            <p><strong>Recall:</strong> ${(base.recall * 100).toFixed(2)}%</p>
            <p><strong>Precision:</strong> ${(base.precision * 100).toFixed(2)}%</p>
        </div>
        <div class="comparison-card">
            <h3>Random Forest</h3>
            <p><strong>F1-Score:</strong> ${(rf.f1 * 100).toFixed(2)}%</p>
            <p><strong>Recall:</strong> ${(rf.recall * 100).toFixed(2)}%</p>
            <p><strong>Precision:</strong> ${(rf.precision * 100).toFixed(2)}%</p>
        </div>
    `;

    document.getElementById('comparisonMetrics').innerHTML = html;

    const bestModel = rf.f1 > base.f1 ? 'Random Forest' : 'Logistic Regression';
    const improvement = Math.abs(rf.f1 - base.f1) * 100;

    document.getElementById('bestModelInfo').innerHTML = `
        <strong>🏆 Best Model: ${bestModel}</strong><br>
        F1-Score Improvement: ${improvement.toFixed(2)}%
    `;

    drawComparisonCharts();
}

function drawComparisonCharts() {
    const canvas = document.getElementById('metricsCompChart');
    const ctx = canvas.getContext('2d');
    
    canvas.width = 500;
    canvas.height = 300;

    const base = modelResults.baseline.testMetrics;
    const rf = modelResults.randomForest.testMetrics;

    const metrics = [
        { name: 'Precision', base: base.precision, rf: rf.precision },
        { name: 'Recall', base: base.recall, rf: rf.recall },
        { name: 'F1-Score', base: base.f1, rf: rf.f1 }
    ];

    const barWidth = 40;
    const barSpacing = 60;
    const startX = 80;

    metrics.forEach((metric, i) => {
        const x = startX + i * (2 * barWidth + barSpacing);
        const baseHeight = metric.base * 200;
        const rfHeight = metric.rf * 200;

        ctx.fillStyle = '#6366f1';
        ctx.fillRect(x, 250 - baseHeight, barWidth, baseHeight);

        ctx.fillStyle = '#10b981';
        ctx.fillRect(x + barWidth + 10, 250 - rfHeight, barWidth, rfHeight);

        ctx.fillStyle = '#1f2937';
        ctx.font = '12px Arial';
        ctx.textAlign = 'center';
        ctx.fillText(metric.name, x + barWidth, 280);
    });

    ctx.fillStyle = '#6366f1';
    ctx.fillRect(50, 20, 20, 20);
    ctx.fillStyle = '#1f2937';
    ctx.fillText('Baseline', 100, 35);

    ctx.fillStyle = '#10b981';
    ctx.fillRect(200, 20, 20, 20);
    ctx.fillStyle = '#1f2937';
    ctx.fillText('Random Forest', 270, 35);
}

function displayFeatureImportance() {
    if (!randomForestModel) return;

    const canvas = document.getElementById('featureImportanceChart');
    const ctx = canvas.getContext('2d');

    canvas.width = 800;
    canvas.height = 500;

    const importances = randomForestModel.featureImportances;
    const features = processedData.featureNames;

    const featureImp = features.map((name, idx) => ({
        name, importance: importances[idx]
    })).sort((a, b) => b.importance - a.importance).slice(0, 15);

    const barHeight = 25;
    const barSpacing = 10;
    const maxWidth = 500;

    featureImp.forEach((feature, idx) => {
        const y = 50 + idx * (barHeight + barSpacing);
        const width = feature.importance * maxWidth;

        ctx.fillStyle = '#6366f1';
        ctx.fillRect(200, y, width, barHeight);

        ctx.fillStyle = '#1f2937';
        ctx.font = '12px Arial';
        ctx.textAlign = 'right';
        ctx.fillText(feature.name, 190, y + barHeight / 2 + 4);

        ctx.textAlign = 'left';
        ctx.fillText((feature.importance * 100).toFixed(2) + '%', 210 + width, y + barHeight / 2 + 4);
    });

    const insights = `
        <h4>Key Insights</h4>
        <ul>
            <li>Top feature: ${featureImp[0].name} (${(featureImp[0].importance * 100).toFixed(2)}% importance)</li>
            <li>Top 3 features account for ${(featureImp.slice(0, 3).reduce((s, f) => s + f.importance, 0) * 100).toFixed(1)}% of importance</li>
            <li>These features are most indicative of fraudulent transactions</li>
        </ul>
    `;

    document.getElementById('importanceInsights').innerHTML = insights;
}

// Download Feature Importance
document.getElementById('downloadImportanceBtn').addEventListener('click', () => {
    const canvas = document.getElementById('featureImportanceChart');
    const link = document.createElement('a');
    link.download = 'feature_importance.png';
    link.href = canvas.toDataURL();
    link.click();
});

// Save Model
document.getElementById('saveModelBtn').addEventListener('click', () => {
    if (!randomForestModel) {
        alert('Train Random Forest model first!');
        return;
    }

    const modelData = {
        type: 'RandomForestClassifier',
        params: {
            nEstimators: randomForestModel.nEstimators,
            maxDepth: randomForestModel.maxDepth,
            minSamplesSplit: randomForestModel.minSamplesSplit,
            minSamplesLeaf: randomForestModel.minSamplesLeaf,
            maxFeatures: randomForestModel.maxFeatures
        },
        featureNames: processedData.featureNames,
        featureImportances: randomForestModel.featureImportances,
        performance: modelResults.randomForest.testMetrics,
        timestamp: new Date().toISOString()
    };

    const blob = new Blob([JSON.stringify(modelData, null, 2)], { type: 'application/json' });
    const link = document.createElement('a');
    link.download = 'random_forest_fraud_model.json';
    link.href = URL.createObjectURL(blob);
    link.click();

    document.getElementById('saveStatus').innerHTML = 
        '<div class="status-message success">✓ Model saved successfully!</div>';
});

// Initialize
console.log('Random Forest Credit Card Fraud Detection Application Loaded');