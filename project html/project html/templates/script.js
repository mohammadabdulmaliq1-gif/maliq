// Advanced JS for Diabetic Retinopathy Web App

// Global variables
let currentResult = null;

// DOM elements
const landingPage = document.getElementById('landing');
const formPage = document.getElementById('formPage');
const enterBtn = document.getElementById('enterBtn');
const predictBtn = document.getElementById('predictBtn');
const newAnalysisBtn = document.getElementById('newAnalysisBtn');
const resultBox = document.getElementById('resultBox');
const patientForm = document.getElementById('patientForm');
const liveRiskBar = document.getElementById('liveRiskBar');
const liveRiskText = document.getElementById('liveRiskText');
const scanInput = document.querySelector('input[name="scan"]');

// Event listeners
enterBtn.addEventListener('click', () => {
  landingPage.style.display = 'none';
  formPage.style.display = 'block';
});

predictBtn.addEventListener('click', async () => {
  if (!patientForm.checkValidity()) {
    patientForm.reportValidity();
    return;
  }
  
  await analyzePatient();
});

newAnalysisBtn.addEventListener('click', () => {
  resultBox.style.display = 'none';
  patientForm.reset();
  liveRiskBar.style.width = '0%';
  liveRiskText.textContent = 'Fill the form to see estimated risk.';
  currentResult = null;
  
  // Remove any existing image preview
  const existingPreview = document.querySelector('.image-preview');
  if (existingPreview) {
    existingPreview.remove();
  }
});

// Handle image file upload
scanInput.addEventListener('change', function(e) {
  const file = e.target.files[0];
  if (file) {
    // Remove any existing preview
    const existingPreview = document.querySelector('.image-preview');
    if (existingPreview) {
      existingPreview.remove();
    }
    
    // Create image preview
    const reader = new FileReader();
    reader.onload = function(e) {
      const preview = document.createElement('div');
      preview.className = 'image-preview';
      preview.innerHTML = `
        <h4>Selected Image Preview</h4>
        <img src="${e.target.result}" alt="Retinal scan preview" style="max-width: 200px; max-height: 150px; border-radius: 8px; margin: 10px 0;">
        <p style="font-size: 0.9rem; color: #ccc; margin: 5px 0;">File: ${file.name}</p>
      `;
      
      // Insert preview after the file input
      const fileInputContainer = scanInput.closest('label');
      fileInputContainer.appendChild(preview);
    };
    reader.readAsDataURL(file);
  }
});

// Form validation and live preview
patientForm.addEventListener('input', updateLivePreview);

function updateLivePreview() {
  const formData = new FormData(patientForm);
  let riskScore = 0;
  let filledFields = 0;
  
  // Calculate risk based on filled fields
  const age = parseInt(formData.get('age')) || 0;
  const hba1c = parseFloat(formData.get('hba1c')) || 0;
  const bmi = parseFloat(formData.get('bmi')) || 0;
  const micro = parseFloat(formData.get('micro')) || 0;
  
  if (age > 0) { riskScore += age > 50 ? 20 : 10; filledFields++; }
  if (hba1c > 0) { riskScore += hba1c > 7 ? 25 : 15; filledFields++; }
  if (bmi > 0) { riskScore += bmi > 30 ? 15 : 10; filledFields++; }
  if (micro > 0) { riskScore += micro > 30 ? 20 : 10; filledFields++; }
  
  if (filledFields > 0) {
    const avgRisk = Math.min(riskScore / filledFields, 100);
    liveRiskBar.style.width = avgRisk + '%';
    liveRiskText.textContent = `Estimated Risk: ${Math.round(avgRisk)}%`;
  } else {
    liveRiskBar.style.width = '0%';
    liveRiskText.textContent = 'Fill the form to see estimated risk.';
  }
}

async function analyzePatient() {
  try {
    predictBtn.disabled = true;
    predictBtn.textContent = 'Analyzing...';
    
    const formData = new FormData(patientForm);
    
    // Parse blood pressure
    const bpValue = formData.get('bp');
    let bpSystolic = 0, bpDiastolic = 0;
    if (bpValue && bpValue.includes('/')) {
      const bpParts = bpValue.split('/');
      bpSystolic = parseFloat(bpParts[0]) || 0;
      bpDiastolic = parseFloat(bpParts[1]) || 0;
    }
    
    const data = {
      Age: parseInt(formData.get('age')) || 0,
      BP_Systolic: bpSystolic,
      BP_Diastolic: bpDiastolic,
      HbA1c: parseFloat(formData.get('hba1c')) || 0,
      BMI: parseFloat(formData.get('bmi')) || 0,
      Glucose_SD: parseFloat(formData.get('glucose')) || 0,
      Triglycerides: parseFloat(formData.get('trig')) || 0,
      Microalbuminuria: parseFloat(formData.get('micro')) || 0,
      Family_history: formData.get('family') || 'No',
      Tobacco_Use: formData.get('smoking') || 'No',
      Alcohol_intake: formData.get('alcohol') || 'No'
    };
    
    console.log('Sending data:', data);
    
    const response = await fetch('/predict', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(data)
    });
    
    console.log('Response status:', response.status);
    
    if (!response.ok) {
      const errorText = await response.text();
      console.error('Server error:', errorText);
      throw new Error(`Server error: ${response.status}`);
    }
    
    const result = await response.json();
    console.log('Received result:', result);
    
    if (result.error) {
      throw new Error(result.error);
    }
    
    currentResult = result;
    
    // Display results
    displayResults(result);
    
  } catch (error) {
    console.error('Error details:', error);
    alert(`Error analyzing patient data: ${error.message}. Please check your input and try again.`);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = 'Analyze Results';
  }
}

function getStageDescription(stage) {
  const descriptions = {
    0: "No Retinopathy - Normal retinal examination with no signs of diabetic eye disease.",
    1: "Mild Non-proliferative Diabetic Retinopathy (NPDR) - Early stage with small areas of balloon-like swelling in the retina's tiny blood vessels (microaneurysms).",
    2: "Moderate NPDR - More extensive microaneurysms and small hemorrhages, with some areas of retinal swelling (edema).",
    3: "Severe NPDR - Many more microaneurysms and hemorrhages, with areas of retinal ischemia (lack of blood flow).",
    4: "Proliferative Diabetic Retinopathy (PDR) - Advanced stage with new blood vessel growth on the retina or optic nerve, which can lead to severe vision loss."
  };
  return descriptions[stage] || "Unknown stage";
}

function getProgressionRiskMessage(stage, risk) {
  if (stage === 0) {
    return `You have a low chance of progressing to the next stage with risk factor ${risk}%. Regular monitoring is recommended.`;
  } else if (stage === 4) {
    return `You are at the most advanced stage. Immediate medical intervention is required with risk factor ${risk}%.`;
  } else {
    return `You have a higher chance of progressing to the next stage with risk factor ${risk}%. Close monitoring and treatment may be needed.`;
  }
}

function displayResults(result) {
  // Get stage-specific descriptions
  const stageDescription = getStageDescription(result.stage);
  const progressionMessage = getProgressionRiskMessage(result.stage, result.risk);
  
  // Update result display with the new format
  document.getElementById('stage').textContent = result.stage;
  document.getElementById('prediction').textContent = stageDescription;
  document.getElementById('risk').textContent = `${result.risk}%`;
  document.getElementById('chance').textContent = progressionMessage;
  document.getElementById('accuracy').textContent = '97.0%';
  
  // Show result box
  resultBox.style.display = 'block';
  
  // Scroll to results
  resultBox.scrollIntoView({ behavior: 'smooth' });
}

// --- Tooltips (native title attribute used) ---
// --- Load last result if exists ---
function showPreviousResultBox(data) {
  const box = document.getElementById("previousResultBox");
  document.getElementById("prevStage").textContent = data.stage;
  document.getElementById("prevPrediction").textContent = data.prediction;
  document.getElementById("prevRisk").textContent = data.risk + "%";
  document.getElementById("prevAccuracy").textContent = data.accuracy + "%";
  document.getElementById("prevNodr").textContent = data.nodr;
  document.getElementById("prevChance").textContent = data.chance;
  box.style.display = "block";
}

document.getElementById("hidePrevBtn").onclick = function() {
  document.getElementById("previousResultBox").style.display = "none";
  localStorage.setItem("hidePrevResult", "1");
};

window.onload = () => {
  const last = localStorage.getItem("lastResult");
  const hidePrev = localStorage.getItem("hidePrevResult");
  if (last && !hidePrev) {
    showPreviousResultBox(JSON.parse(last));
  }
  if (last) {
    if (confirm("Load your last analysis result?")) {
      showResult(JSON.parse(last));
      document.getElementById("formPage").style.display = "block";
      document.getElementById("landing").style.display = "none";
    }
  }
};
  