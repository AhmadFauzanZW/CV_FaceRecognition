# Flutter Mobile Integration Guide for Face Recognition

## 📋 Overview
This guide provides the Flutter developer with complete implementation details for integrating face recognition into the mobile application.

## 🎯 Technical Requirements

### Dependencies
Add these to your `pubspec.yaml`:
```yaml
dependencies:
  flutter:
    sdk: flutter
  camera: ^0.10.5+5
  image: ^4.1.3
  http: ^1.1.0
  path_provider: ^2.1.1
  permission_handler: ^11.0.1
  pytorch_lite: ^0.2.0  # For PyTorch Mobile
  tflite_flutter: ^0.10.4  # Alternative if using ONNX runtime
  face_detector: ^0.0.2  # For face detection preprocessing
  dio: ^5.3.2  # For HTTP requests
  flutter_image_compress: ^2.0.4
  
dev_dependencies:
  flutter_lints: ^3.0.0
```

### Platform Configuration

#### Android (`android/app/build.gradle`)
```gradle
android {
    compileSdkVersion 34
    
    defaultConfig {
        minSdkVersion 21  // Required for PyTorch Mobile
        targetSdkVersion 34
    }
}

dependencies {
    implementation 'org.pytorch:pytorch_android_lite:1.12.2'
    implementation 'org.pytorch:pytorch_android_torchvision:1.12.2'
}
```

#### iOS (`ios/Podfile`)
```ruby
platform :ios, '12.0'

target 'Runner' do
  use_frameworks!
  pod 'LibTorch-Lite'
end
```

## 🏗️ Core Architecture

### 1. Face Recognition Service
```dart
// lib/services/face_recognition_service.dart
import 'dart:typed_data';
import 'dart:io';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:pytorch_lite/pytorch_lite.dart';

class FaceRecognitionService {
  static const platform = MethodChannel('face_recognition');
  
  ModelObjectDetection? _model;
  bool _isInitialized = false;
  
  // Model configuration
  static const int inputSize = 224;
  static const List<double> normMean = [0.485, 0.456, 0.406];
  static const List<double> normStd = [0.229, 0.224, 0.225];
  static const double similarityThreshold = 0.7;
  
  Future<bool> initializeModel() async {
    if (_isInitialized) return true;
    
    try {
      // Load model from assets
      String modelPath = await _getAssetPath('models/face_recognition_mobile.ptl');
      
      _model = await PytorchLite.loadObjectDetectionModel(
        modelPath, 
        inputSize, 
        inputSize,
        labelPath: await _getAssetPath('models/class_labels.txt')
      );
      
      _isInitialized = true;
      print('✅ Face recognition model initialized successfully');
      return true;
    } catch (e) {
      print('❌ Failed to initialize model: $e');
      return false;
    }
  }
  
  Future<String> _getAssetPath(String asset) async {
    final ByteData data = await rootBundle.load(asset);
    final Directory tempDir = Directory.systemTemp;
    final File tempFile = File('${tempDir.path}/${asset.split('/').last}');
    await tempFile.writeAsBytes(data.buffer.asUint8List());
    return tempFile.path;
  }
  
  Future<List<double>?> extractEmbedding(File imageFile) async {
    if (!_isInitialized) {
      await initializeModel();
    }
    
    try {
      // Preprocess image
      Uint8List preprocessedImage = await _preprocessImage(imageFile);
      
      // Run inference
      List<dynamic> results = await _model!.getImagePrediction(
        imageFile,
        minimumScore: 0.1,
        IOUThreshold: 0.3,
      );
      
      // Extract embedding (you might need to modify based on your model output)
      if (results.isNotEmpty) {
        return _extractEmbeddingFromResults(results);
      }
      
      return null;
    } catch (e) {
      print('❌ Error extracting embedding: $e');
      return null;
    }
  }
  
  Future<Uint8List> _preprocessImage(File imageFile) async {
    // Read and decode image
    img.Image? image = img.decodeImage(await imageFile.readAsBytes());
    if (image == null) throw Exception('Failed to decode image');
    
    // Resize to model input size
    img.Image resized = img.copyResize(image, width: inputSize, height: inputSize);
    
    // Convert to RGB and normalize
    List<double> normalizedPixels = [];
    
    for (int y = 0; y < inputSize; y++) {
      for (int x = 0; x < inputSize; x++) {
        img.Pixel pixel = resized.getPixel(x, y);
        
        // Normalize each channel
        double r = (pixel.r / 255.0 - normMean[0]) / normStd[0];
        double g = (pixel.g / 255.0 - normMean[1]) / normStd[1];  
        double b = (pixel.b / 255.0 - normMean[2]) / normStd[2];
        
        normalizedPixels.addAll([r, g, b]);
      }
    }
    
    // Convert to bytes for model input
    return Float32List.fromList(normalizedPixels).buffer.asUint8List();
  }
  
  List<double> _extractEmbeddingFromResults(List<dynamic> results) {
    // This depends on your specific model output format
    // Adjust based on how your PyTorch model returns embeddings
    return List<double>.from(results[0]['embedding'] ?? []);
  }
  
  double calculateSimilarity(List<double> embedding1, List<double> embedding2) {
    if (embedding1.length != embedding2.length) {
      throw ArgumentError('Embeddings must have the same length');
    }
    
    // Cosine similarity
    double dotProduct = 0.0;
    double norm1 = 0.0;
    double norm2 = 0.0;
    
    for (int i = 0; i < embedding1.length; i++) {
      dotProduct += embedding1[i] * embedding2[i];
      norm1 += embedding1[i] * embedding1[i];
      norm2 += embedding2[i] * embedding2[i];
    }
    
    if (norm1 == 0.0 || norm2 == 0.0) return 0.0;
    
    return dotProduct / (Math.sqrt(norm1) * Math.sqrt(norm2));
  }
  
  bool isMatch(List<double> embedding1, List<double> embedding2) {
    double similarity = calculateSimilarity(embedding1, embedding2);
    return similarity >= similarityThreshold;
  }
}
```

### 2. Face Registration Manager
```dart
// lib/services/face_registration_manager.dart
import 'dart:io';
import 'dart:math' as math;
import 'package:camera/camera.dart';

enum RegistrationStep {
  frontFace,
  leftProfile,
  rightProfile,
  topAngle,
  bottomAngle,
  completed
}

class FaceRegistrationManager {
  final FaceRecognitionService _faceService = FaceRecognitionService();
  
  List<List<double>> collectedEmbeddings = [];
  List<File> capturedImages = [];
  RegistrationStep currentStep = RegistrationStep.frontFace;
  
  // Registration configuration
  static const int requiredPhotos = 5;
  static const int maxPhotosPerAngle = 2;
  static const double minFaceSize = 0.15; // Minimum face size relative to image
  static const double maxFaceSize = 0.8;  // Maximum face size relative to image
  
  Map<RegistrationStep, String> get stepInstructions => {
    RegistrationStep.frontFace: 'Look straight at the camera',
    RegistrationStep.leftProfile: 'Turn your head slightly to the left',
    RegistrationStep.rightProfile: 'Turn your head slightly to the right',
    RegistrationStep.topAngle: 'Tilt your head slightly up',
    RegistrationStep.bottomAngle: 'Tilt your head slightly down',
    RegistrationStep.completed: 'Registration completed!',
  };
  
  Map<RegistrationStep, double> get stepProgress => {
    RegistrationStep.frontFace: 0.2,
    RegistrationStep.leftProfile: 0.4,
    RegistrationStep.rightProfile: 0.6,
    RegistrationStep.topAngle: 0.8,
    RegistrationStep.bottomAngle: 1.0,
    RegistrationStep.completed: 1.0,
  };
  
  Future<RegistrationResult> captureAndProcessImage(File imageFile) async {
    try {
      // 1. Validate image quality
      ImageQuality quality = await _validateImageQuality(imageFile);
      if (!quality.isValid) {
        return RegistrationResult.error(quality.message);
      }
      
      // 2. Extract face embedding
      List<double>? embedding = await _faceService.extractEmbedding(imageFile);
      if (embedding == null) {
        return RegistrationResult.error('No face detected in image');
      }
      
      // 3. Check for duplicate angles (avoid too similar photos)
      if (await _isDuplicateAngle(embedding)) {
        return RegistrationResult.error('Please try a different angle');
      }
      
      // 4. Store valid capture
      collectedEmbeddings.add(embedding);
      capturedImages.add(imageFile);
      
      // 5. Move to next step
      _advanceToNextStep();
      
      return RegistrationResult.success(
        currentStep: currentStep,
        progress: stepProgress[currentStep]!,
        totalPhotos: collectedEmbeddings.length,
      );
      
    } catch (e) {
      return RegistrationResult.error('Failed to process image: $e');
    }
  }
  
  Future<ImageQuality> _validateImageQuality(File imageFile) async {
    try {
      // Check file size
      int fileSize = await imageFile.length();
      if (fileSize < 10 * 1024) { // Less than 10KB
        return ImageQuality.invalid('Image file too small');
      }
      if (fileSize > 5 * 1024 * 1024) { // More than 5MB
        return ImageQuality.invalid('Image file too large');
      }
      
      // Check image dimensions and quality
      img.Image? image = img.decodeImage(await imageFile.readAsBytes());
      if (image == null) {
        return ImageQuality.invalid('Invalid image format');
      }
      
      if (image.width < 200 || image.height < 200) {
        return ImageQuality.invalid('Image resolution too low');
      }
      
      // Check brightness and contrast (basic quality metrics)
      double brightness = _calculateBrightness(image);
      if (brightness < 50 || brightness > 200) {
        return ImageQuality.invalid('Image too dark or too bright');
      }
      
      return ImageQuality.valid();
      
    } catch (e) {
      return ImageQuality.invalid('Error validating image: $e');
    }
  }
  
  double _calculateBrightness(img.Image image) {
    int totalBrightness = 0;
    int pixelCount = image.width * image.height;
    
    for (int y = 0; y < image.height; y++) {
      for (int x = 0; x < image.width; x++) {
        img.Pixel pixel = image.getPixel(x, y);
        // Calculate perceived brightness
        totalBrightness += ((pixel.r * 299 + pixel.g * 587 + pixel.b * 114) / 1000).round();
      }
    }
    
    return totalBrightness / pixelCount;
  }
  
  Future<bool> _isDuplicateAngle(List<double> newEmbedding) async {
    const double duplicateThreshold = 0.95; // Very high similarity indicates duplicate
    
    for (List<double> existingEmbedding in collectedEmbeddings) {
      double similarity = _faceService.calculateSimilarity(newEmbedding, existingEmbedding);
      if (similarity > duplicateThreshold) {
        return true;
      }
    }
    return false;
  }
  
  void _advanceToNextStep() {
    switch (currentStep) {
      case RegistrationStep.frontFace:
        currentStep = RegistrationStep.leftProfile;
        break;
      case RegistrationStep.leftProfile:
        currentStep = RegistrationStep.rightProfile;
        break;
      case RegistrationStep.rightProfile:
        currentStep = RegistrationStep.topAngle;
        break;
      case RegistrationStep.topAngle:
        currentStep = RegistrationStep.bottomAngle;
        break;
      case RegistrationStep.bottomAngle:
        currentStep = RegistrationStep.completed;
        break;
      case RegistrationStep.completed:
        break;
    }
  }
  
  bool get isRegistrationComplete => currentStep == RegistrationStep.completed;
  
  List<double> getFinalEmbedding() {
    if (!isRegistrationComplete || collectedEmbeddings.isEmpty) {
      throw StateError('Registration not completed');
    }
    
    // Calculate average embedding from all captured photos
    List<double> avgEmbedding = List.filled(collectedEmbeddings[0].length, 0.0);
    
    for (List<double> embedding in collectedEmbeddings) {
      for (int i = 0; i < embedding.length; i++) {
        avgEmbedding[i] += embedding[i];
      }
    }
    
    // Average and normalize
    for (int i = 0; i < avgEmbedding.length; i++) {
      avgEmbedding[i] /= collectedEmbeddings.length;
    }
    
    return _normalizeEmbedding(avgEmbedding);
  }
  
  List<double> _normalizeEmbedding(List<double> embedding) {
    double norm = math.sqrt(embedding.map((e) => e * e).reduce((a, b) => a + b));
    return embedding.map((e) => e / norm).toList();
  }
  
  void reset() {
    collectedEmbeddings.clear();
    capturedImages.clear();
    currentStep = RegistrationStep.frontFace;
  }
}

class RegistrationResult {
  final bool success;
  final String? error;
  final RegistrationStep? currentStep;
  final double? progress;
  final int? totalPhotos;
  
  RegistrationResult._({
    required this.success,
    this.error,
    this.currentStep,
    this.progress,
    this.totalPhotos,
  });
  
  factory RegistrationResult.success({
    required RegistrationStep currentStep,
    required double progress,
    required int totalPhotos,
  }) => RegistrationResult._(
    success: true,
    currentStep: currentStep,
    progress: progress,
    totalPhotos: totalPhotos,
  );
  
  factory RegistrationResult.error(String message) => RegistrationResult._(
    success: false,
    error: message,
  );
}

class ImageQuality {
  final bool isValid;
  final String message;
  
  ImageQuality._({required this.isValid, required this.message});
  
  factory ImageQuality.valid() => ImageQuality._(isValid: true, message: 'Valid');
  factory ImageQuality.invalid(String message) => ImageQuality._(isValid: false, message: message);
}
```

## 📱 UI Implementation

### 3. Registration Screen
```dart
// lib/screens/face_registration_screen.dart
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';

class FaceRegistrationScreen extends StatefulWidget {
  final String userId;
  
  const FaceRegistrationScreen({Key? key, required this.userId}) : super(key: key);
  
  @override
  State<FaceRegistrationScreen> createState() => _FaceRegistrationScreenState();
}

class _FaceRegistrationScreenState extends State<FaceRegistrationScreen> 
    with TickerProviderStateMixin {
  
  CameraController? _cameraController;
  late FaceRegistrationManager _registrationManager;
  
  bool _isInitialized = false;
  bool _isCapturing = false;
  late AnimationController _pulseController;
  late AnimationController _progressController;
  
  @override
  void initState() {
    super.initState();
    _registrationManager = FaceRegistrationManager();
    _pulseController = AnimationController(
      duration: Duration(seconds: 2),
      vsync: this,
    )..repeat(reverse: true);
    _progressController = AnimationController(
      duration: Duration(milliseconds: 500),
      vsync: this,
    );
    _initializeCamera();
  }
  
  Future<void> _initializeCamera() async {
    try {
      final cameras = await availableCameras();
      final frontCamera = cameras.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.front,
        orElse: () => cameras.first,
      );
      
      _cameraController = CameraController(
        frontCamera,
        ResolutionPreset.high,
        enableAudio: false,
      );
      
      await _cameraController!.initialize();
      
      if (mounted) {
        setState(() {
          _isInitialized = true;
        });
      }
    } catch (e) {
      _showError('Failed to initialize camera: $e');
    }
  }
  
  Future<void> _capturePhoto() async {
    if (_isCapturing || !_isInitialized) return;
    
    setState(() {
      _isCapturing = true;
    });
    
    try {
      final XFile photo = await _cameraController!.takePicture();
      final File imageFile = File(photo.path);
      
      final result = await _registrationManager.captureAndProcessImage(imageFile);
      
      if (result.success) {
        _progressController.animateTo(result.progress!);
        
        if (_registrationManager.isRegistrationComplete) {
          await _completeRegistration();
        } else {
          _showSuccess('Photo captured! ${result.totalPhotos}/5 completed');
        }
      } else {
        _showError(result.error!);
      }
      
    } catch (e) {
      _showError('Failed to capture photo: $e');
    } finally {
      setState(() {
        _isCapturing = false;
      });
    }
  }
  
  Future<void> _completeRegistration() async {
    try {
      final finalEmbedding = _registrationManager.getFinalEmbedding();
      
      // Send to backend
      final success = await _sendEmbeddingToBackend(widget.userId, finalEmbedding);
      
      if (success) {
        _showSuccess('Registration completed successfully!');
        Navigator.of(context).pop(true);
      } else {
        _showError('Failed to save registration');
      }
      
    } catch (e) {
      _showError('Failed to complete registration: $e');
    }
  }
  
  Future<bool> _sendEmbeddingToBackend(String userId, List<double> embedding) async {
    // Implement API call to your backend
    // This is a placeholder - replace with actual implementation
    await Future.delayed(Duration(seconds: 2)); // Simulate network call
    return true;
  }
  
  void _showError(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        backgroundColor: Colors.red,
        duration: Duration(seconds: 3),
      ),
    );
  }
  
  void _showSuccess(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        backgroundColor: Colors.green,
        duration: Duration(seconds: 2),
      ),
    );
  }
  
  @override
  Widget build(BuildContext context) {
    if (!_isInitialized) {
      return Scaffold(
        body: Center(
          child: CircularProgressIndicator(),
        ),
      );
    }
    
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: Text('Face Registration'),
        backgroundColor: Colors.transparent,
        elevation: 0,
      ),
      body: Stack(
        children: [
          // Camera preview
          Positioned.fill(
            child: CameraPreview(_cameraController!),
          ),
          
          // Face guide overlay
          Positioned.fill(
            child: CustomPaint(
              painter: FaceGuidePainter(),
            ),
          ),
          
          // Instructions at top
          Positioned(
            top: 100,
            left: 20,
            right: 20,
            child: Container(
              padding: EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: Colors.black54,
                borderRadius: BorderRadius.circular(8),
              ),
              child: Column(
                children: [
                  Text(
                    _registrationManager.stepInstructions[_registrationManager.currentStep]!,
                    style: TextStyle(
                      color: Colors.white,
                      fontSize: 18,
                      fontWeight: FontWeight.bold,
                    ),
                    textAlign: TextAlign.center,
                  ),
                  SizedBox(height: 10),
                  AnimatedBuilder(
                    animation: _progressController,
                    builder: (context, child) {
                      return LinearProgressIndicator(
                        value: _progressController.value,
                        backgroundColor: Colors.white24,
                        valueColor: AlwaysStoppedAnimation<Color>(Colors.green),
                      );
                    },
                  ),
                  SizedBox(height: 5),
                  Text(
                    '${_registrationManager.collectedEmbeddings.length}/5 photos captured',
                    style: TextStyle(
                      color: Colors.white70,
                      fontSize: 14,
                    ),
                  ),
                ],
              ),
            ),
          ),
          
          // Capture button at bottom
          Positioned(
            bottom: 100,
            left: 0,
            right: 0,
            child: Center(
              child: AnimatedBuilder(
                animation: _pulseController,
                builder: (context, child) {
                  return Transform.scale(
                    scale: 1.0 + (_pulseController.value * 0.1),
                    child: GestureDetector(
                      onTap: _capturePhoto,
                      child: Container(
                        width: 80,
                        height: 80,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: _isCapturing ? Colors.grey : Colors.white,
                          border: Border.all(color: Colors.blue, width: 4),
                        ),
                        child: _isCapturing
                          ? CircularProgressIndicator(
                              color: Colors.blue,
                            )
                          : Icon(
                              Icons.camera_alt,
                              color: Colors.blue,
                              size: 35,
                            ),
                      ),
                    ),
                  );
                },
              ),
            ),
          ),
        ],
      ),
    );
  }
  
  @override
  void dispose() {
    _cameraController?.dispose();
    _pulseController.dispose();
    _progressController.dispose();
    super.dispose();
  }
}

// Custom painter for face guide overlay
class FaceGuidePainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = Colors.white70
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0;
    
    // Draw oval face guide in center
    final center = Offset(size.width / 2, size.height / 2);
    final ovalRect = Rect.fromCenter(
      center: center,
      width: size.width * 0.6,
      height: size.height * 0.4,
    );
    
    canvas.drawOval(ovalRect, paint);
    
    // Draw corner guides
    final cornerPaint = Paint()
      ..color = Colors.white
      ..style = PaintingStyle.stroke
      ..strokeWidth = 4.0;
    
    final cornerSize = 30.0;
    final corners = [
      // Top-left
      Offset(ovalRect.left, ovalRect.top),
      // Top-right
      Offset(ovalRect.right, ovalRect.top),
      // Bottom-left
      Offset(ovalRect.left, ovalRect.bottom),
      // Bottom-right
      Offset(ovalRect.right, ovalRect.bottom),
    ];
    
    for (final corner in corners) {
      canvas.drawLine(
        corner,
        Offset(corner.dx + (corner.dx < center.dx ? cornerSize : -cornerSize), corner.dy),
        cornerPaint,
      );
      canvas.drawLine(
        corner,
        Offset(corner.dx, corner.dy + (corner.dy < center.dy ? cornerSize : -cornerSize)),
        cornerPaint,
      );
    }
  }
  
  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}
```

## 🔒 Liveness Detection Implementation

### 4. Liveness Detection Service
```dart
// lib/services/liveness_detection_service.dart
enum LivenessChallenge {
  blink,
  smile,
  turnLeft,
  turnRight,
  nod,
}

class LivenessDetectionService {
  final FaceDetector _faceDetector = FaceDetector();
  
  static const Duration challengeTimeout = Duration(seconds: 5);
  static const int requiredBlinks = 2;
  static const double smileThreshold = 0.7;
  static const double headTurnThreshold = 15.0; // degrees
  
  Future<LivenessResult> performLivenessCheck(List<LivenessChallenge> challenges) async {
    List<LivenessChallengeResult> results = [];
    
    for (LivenessChallenge challenge in challenges) {
      LivenessChallengeResult result = await _performSingleChallenge(challenge);
      results.add(result);
      
      if (!result.passed) {
        return LivenessResult.failed(
          'Failed challenge: ${challenge.toString()}',
          results,
        );
      }
    }
    
    return LivenessResult.passed(results);
  }
  
  Future<LivenessChallengeResult> _performSingleChallenge(LivenessChallenge challenge) async {
    switch (challenge) {
      case LivenessChallenge.blink:
        return await _detectBlinks();
      case LivenessChallenge.smile:
        return await _detectSmile();
      case LivenessChallenge.turnLeft:
        return await _detectHeadTurn(-headTurnThreshold);
      case LivenessChallenge.turnRight:
        return await _detectHeadTurn(headTurnThreshold);
      case LivenessChallenge.nod:
        return await _detectNod();
    }
  }
  
  Future<LivenessChallengeResult> _detectBlinks() async {
    // Implement blink detection logic
    // This is a simplified version - you'd need actual face detection
    int blinkCount = 0;
    DateTime startTime = DateTime.now();
    
    while (DateTime.now().difference(startTime) < challengeTimeout) {
      // Detect face and check eye openness
      // Increment blinkCount when blink detected
      await Future.delayed(Duration(milliseconds: 100));
      
      // Simulate blink detection for demo
      if (DateTime.now().difference(startTime).inSeconds > 2) {
        blinkCount = requiredBlinks;
        break;
      }
    }
    
    bool passed = blinkCount >= requiredBlinks;
    return LivenessChallengeResult(
      challenge: LivenessChallenge.blink,
      passed: passed,
      confidence: passed ? 0.9 : 0.3,
      details: 'Detected $blinkCount blinks (required: $requiredBlinks)',
    );
  }
  
  Future<LivenessChallengeResult> _detectSmile() async {
    // Implement smile detection
    DateTime startTime = DateTime.now();
    double maxSmileScore = 0.0;
    
    while (DateTime.now().difference(startTime) < challengeTimeout) {
      // Detect smile probability
      // Update maxSmileScore
      await Future.delayed(Duration(milliseconds: 100));
      
      // Simulate for demo
      if (DateTime.now().difference(startTime).inSeconds > 1) {
        maxSmileScore = 0.8;
        break;
      }
    }
    
    bool passed = maxSmileScore >= smileThreshold;
    return LivenessChallengeResult(
      challenge: LivenessChallenge.smile,
      passed: passed,
      confidence: maxSmileScore,
      details: 'Max smile score: ${maxSmileScore.toStringAsFixed(2)}',
    );
  }
  
  Future<LivenessChallengeResult> _detectHeadTurn(double targetAngle) async {
    // Implement head turn detection
    DateTime startTime = DateTime.now();
    double maxTurnAngle = 0.0;
    
    while (DateTime.now().difference(startTime) < challengeTimeout) {
      // Detect head pose angles
      await Future.delayed(Duration(milliseconds: 100));
      
      // Simulate for demo
      if (DateTime.now().difference(startTime).inSeconds > 2) {
        maxTurnAngle = targetAngle.abs();
        break;
      }
    }
    
    bool passed = maxTurnAngle >= targetAngle.abs() * 0.8; // 80% of target
    return LivenessChallengeResult(
      challenge: targetAngle > 0 ? LivenessChallenge.turnRight : LivenessChallenge.turnLeft,
      passed: passed,
      confidence: passed ? 0.85 : 0.4,
      details: 'Max turn angle: ${maxTurnAngle.toStringAsFixed(1)}°',
    );
  }
  
  Future<LivenessChallengeResult> _detectNod() async {
    // Implement nod detection (vertical head movement)
    DateTime startTime = DateTime.now();
    bool nodDetected = false;
    
    while (DateTime.now().difference(startTime) < challengeTimeout) {
      // Detect vertical head movement
      await Future.delayed(Duration(milliseconds: 100));
      
      // Simulate for demo
      if (DateTime.now().difference(startTime).inSeconds > 2) {
        nodDetected = true;
        break;
      }
    }
    
    return LivenessChallengeResult(
      challenge: LivenessChallenge.nod,
      passed: nodDetected,
      confidence: nodDetected ? 0.8 : 0.2,
      details: nodDetected ? 'Nod detected' : 'No nod detected',
    );
  }
}

class LivenessResult {
  final bool passed;
  final String? failureReason;
  final List<LivenessChallengeResult> challengeResults;
  final double overallScore;
  
  LivenessResult._({
    required this.passed,
    this.failureReason,
    required this.challengeResults,
    required this.overallScore,
  });
  
  factory LivenessResult.passed(List<LivenessChallengeResult> results) {
    double avgScore = results.map((r) => r.confidence).reduce((a, b) => a + b) / results.length;
    return LivenessResult._(
      passed: true,
      challengeResults: results,
      overallScore: avgScore,
    );
  }
  
  factory LivenessResult.failed(String reason, List<LivenessChallengeResult> results) {
    double avgScore = results.isNotEmpty 
      ? results.map((r) => r.confidence).reduce((a, b) => a + b) / results.length
      : 0.0;
    return LivenessResult._(
      passed: false,
      failureReason: reason,
      challengeResults: results,
      overallScore: avgScore,
    );
  }
}

class LivenessChallengeResult {
  final LivenessChallenge challenge;
  final bool passed;
  final double confidence;
  final String details;
  
  LivenessChallengeResult({
    required this.challenge,
    required this.passed,
    required this.confidence,
    required this.details,
  });
}
```

## 🎯 Best Practices & Recommendations

### Registration Process Optimization
1. **Photo Count**: 5 photos minimum (front, left profile, right profile, slight up, slight down)
2. **Quality Control**: Implement brightness, blur, and face size validation
3. **Angle Diversity**: Ensure different angles to improve recognition accuracy
4. **Embedding Averaging**: Combine multiple embeddings for robust representation

### Liveness Detection Strategy
1. **Multi-Challenge**: Use 2-3 random challenges per session
2. **Time Limits**: 5-second timeout per challenge
3. **Fallback Options**: Provide alternative challenges for accessibility
4. **Security Levels**: Adjust challenge difficulty based on security requirements

### Performance Optimization
1. **Model Caching**: Keep model loaded in memory
2. **Image Preprocessing**: Optimize on background thread
3. **Batch Processing**: Process multiple embeddings together when possible
4. **Network Optimization**: Compress embeddings before transmission

### Security Considerations
1. **Local Processing**: Perform face detection locally
2. **Encrypted Transmission**: Use HTTPS for all API calls
3. **Biometric Data Protection**: Follow platform guidelines for biometric data
4. **User Consent**: Ensure proper consent flow for biometric enrollment