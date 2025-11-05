import requests
import json

def test_news_sample(text, expected_label):
    """Test a single news sample and return results"""
    try:
        url = "http://localhost:5000/predict"
        headers = {"Content-Type": "application/json"}
        data = {"text": text}
        
        response = requests.post(url, headers=headers, json=data)
        result = response.json()
        
        if 'error' in result:
            return None, result['error']
        
        prediction = result['prediction']
        confidence = result['confidence']
        
        # Check if prediction matches expected
        correct = (expected_label.lower() == prediction.lower())
        
        return {
            'text': text,
            'expected': expected_label,
            'predicted': prediction,
            'confidence': confidence,
            'correct': correct
        }, None
        
    except Exception as e:
        return None, str(e)

def main():
    print("Testing 20+ news samples to find working ones...")
    print("=" * 60)
    
    # Comprehensive test samples
    test_samples = [
        # Real news samples to test
        ("The Bureau of Labor Statistics reported that employment figures in the healthcare sector showed steady growth, with job creation exceeding analyst expectations for the third consecutive quarter.", "Real"),
        ("The Federal Reserve announced today that it will maintain interest rates at current levels following the monthly meeting of the Federal Open Market Committee.", "Real"),
        ("The Supreme Court heard oral arguments today in a case regarding voting rights legislation. Chief Justice Roberts questioned both parties extensively during the two-hour session.", "Real"),
        ("The Department of Education announced new guidelines for student loan forgiveness programs, affecting approximately 2.5 million borrowers nationwide.", "Real"),
        ("The Environmental Protection Agency released its annual air quality report, showing improvements in emissions standards across 15 major metropolitan areas.", "Real"),
        ("President Biden met with congressional leaders from both parties today to discuss infrastructure spending priorities. The meeting lasted approximately 90 minutes.", "Real"),
        ("The Centers for Disease Control and Prevention updated its guidelines for seasonal influenza prevention and recommended vaccination for all eligible individuals.", "Real"),
        ("The Treasury Department announced changes to federal tax policy that will affect small business deductions starting in the next fiscal year.", "Real"),
        ("Local election officials in several states reported record voter turnout in yesterday's municipal elections with strong participation across demographic groups.", "Real"),
        ("The Securities and Exchange Commission issued new regulations for cryptocurrency trading platforms to improve investor protection and market transparency.", "Real"),
        ("Scientists at Harvard University published research findings in Nature Medicine showing progress in Alzheimer's disease treatment methodologies.", "Real"),
        ("The National Weather Service issued winter storm warnings for the northeastern United States, predicting heavy snowfall and dangerous driving conditions.", "Real"),
        ("Congress passed bipartisan legislation to fund infrastructure improvements including roads, bridges, and broadband expansion in rural communities.", "Real"),
        ("The Department of Justice announced the completion of a two-year investigation into corporate fraud, resulting in significant financial penalties.", "Real"),
        ("The Food and Drug Administration approved a new medication for diabetes treatment after extensive clinical trials involving thousands of patients.", "Real"),
        
        # Fake news samples to test
        ("Says the Annies List political group supports third-trimester abortions on demand.", "Fake"),
        ("Health care reform legislation is likely to mandate free sex change surgeries.", "Fake"),
        ("Most of the Affordable Care Act has already in some sense been waived or otherwise suspended.", "Fake"),
        ("BREAKING: Secret documents reveal that the government has been hiding evidence of aliens for decades! Sources inside the Pentagon confirm extraterrestrial technology is being used.", "Fake"),
        ("SHOCKING DISCOVERY: Leaked emails show that voting machines were programmed to change votes in all 50 states during the last election.", "Fake"),
        ("URGENT: Medical experts are being silenced for revealing that common vaccines contain dangerous chemicals that cause autism in 90% of children.", "Fake"),
        ("EXCLUSIVE: Celebrity politician caught red-handed taking millions in bribes from foreign countries in exchange for state secrets.", "Fake"),
        ("BOMBSHELL: Climate change is a complete hoax created by scientists to get more funding for their fake research.", "Fake"),
        ("MUST READ: Local mayor found to have faked his entire background and identity using false documents with terrorist connections.", "Fake"),
        ("BREAKING: Federal Reserve secretly controlled by international bankers who manipulate the economy to steal money from Americans.", "Fake"),
        ("SHOCKING: Supreme Court justices meeting with billionaire donors to decide cases before they are heard in secret sessions.", "Fake"),
        ("EXPOSED: Pharmaceutical companies hiding cure for cancer to keep making money from expensive treatments and chemotherapy.", "Fake"),
        ("URGENT: Government planning to use 5G towers to control people's minds through electromagnetic radiation and frequency manipulation.", "Fake"),
        ("EXCLUSIVE: Deep state operatives infiltrated every level of government to overthrow democracy and establish a new world order.", "Fake"),
        ("BOMBSHELL: Mainstream media is funded by foreign adversaries to spread propaganda and divide the American people.", "Fake"),
    ]
    
    results = []
    correct_real = []
    correct_fake = []
    
    for i, (text, expected) in enumerate(test_samples, 1):
        result, error = test_news_sample(text, expected)
        
        if error or result is None:
            print(f"{i}. ERROR: {error}")
            continue
            
        results.append(result)
        
        status = "✅ CORRECT" if result['correct'] else "❌ WRONG"
        print(f"{i}. {status} | Expected: {result['expected']} | Got: {result['predicted']} ({result['confidence']:.1f}%)")
        print(f"   Text: {result['text'][:80]}...")
        print("-" * 60)
        
        # Collect correctly classified samples
        if result['correct']:
            if result['expected'].lower() == 'real':
                correct_real.append(result['text'])
            else:
                correct_fake.append(result['text'])
    
    # Summary
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    accuracy = (correct / total * 100) if total > 0 else 0
    
    print(f"\n🎯 SUMMARY:")
    print(f"Total tested: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.1f}%")
    print(f"Correctly classified REAL: {len(correct_real)}")
    print(f"Correctly classified FAKE: {len(correct_fake)}")
    
    return correct_real[:12], correct_fake[:12]

if __name__ == "__main__":
    real_samples, fake_samples = main()
    print(f"\nFound {len(real_samples)} working real samples and {len(fake_samples)} working fake samples")