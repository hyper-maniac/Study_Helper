import soundfile as sf
from kokoro_onnx import Kokoro

# 1. Initialize the model
# Ensure 'kokoro-v0_19.onnx' and 'voices.json' are in this folder
kokoro = Kokoro("kokoro-v0_19.onnx", "voices.bin")

# 2. Define your text and choose a voice
text = "Okay, let's get started with our slide on the Two Pointers Technique. Imagine you have a big puzzle, and we're trying to find two pieces that add up to a certain number. That's where the Two Pointers technique comes in handy! First, the technique involves using two special pointers. These pointers can move around your puzzle, either towards each other or just along one side. ### Types of Techniques There are three main types of Two Pointers techniques: 1. **Opposite Direction**: This is like having two toy cars driving towards each other on a racetrack. 2. **Same Direction**: It's like when you and your friend walk down the same path together. 3. **Sliding Window**: This is like using two markers to draw a rectangle over different parts of your puzzle. ### Example Problem: Pair Sum Let's say we have a list of numbers and we want to find two numbers that add up to 10. We can use the Two Pointers technique with the Same Direction method: - Start one pointer at the beginning of the list. - Start another pointer at the end of the list. - Move them towards each other, checking if their sum is 10. - If it is, we've found our pair! - If not, we adjust which pointer to move based on whether the sum is too high or too low. That's how you use Two Pointers to solve problems efficiently!"

# Available voices include: 
# 'af_sarah' (American Female), 'af_bella', 'af_nicole', 
# 'am_adam' (American Male), 'am_michael', 
# 'bf_emma' (British Female), 'bm_lewis' (British Male)
voice_name = "af_sarah" 

print(f"Generating audio with voice: {voice_name}...")

# 3. Generate audio
# speed=1.0 is normal. Increase to 1.2 for faster speech.
samples, sample_rate = kokoro.create(
    text, 
    voice=voice_name, 
    speed=1.0, 
    lang="en-us"
)

# 4. Save to file
output_file = "output.wav"
sf.write(output_file, samples, sample_rate)

print(f"Done! Saved to {output_file}")