import React, { useState, useRef, useEffect } from 'react';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { Button } from '../Button';
import { Card } from '../Card';
import { ArrowLeftIcon, UploadIcon, CheckCircleIcon, AlertTriangleIcon, RefreshCwIcon } from '../icons/UtilIcons';
import { analyzeHand, HandAnalysisResult } from '../../lib/handAnalysis';
import { HandGender } from '../../types';

const HAND_CONNECTIONS: [number, number][] = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
];

interface PhotoUploadSizerProps {
    onBack: () => void;
    onComplete: (size: any) => void; // Replace 'any' with proper result type if available
}

export const PhotoUploadSizer = ({ onBack, onComplete }: PhotoUploadSizerProps) => {
    const [imageSrc, setImageSrc] = useState<string | null>(null);
    const [isProcessing, setIsProcessing] = useState(false);
    const [isModelReady, setIsModelReady] = useState(false);
    const [analysisResult, setAnalysisResult] = useState<HandAnalysisResult | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [selectedGender, setSelectedGender] = useState<HandGender>('female');

    const fileInputRef = useRef<HTMLInputElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const imageRef = useRef<HTMLImageElement>(null);
    const handLandmarkerRef = useRef<HandLandmarker | null>(null);
    const selectedGenderRef = useRef<HandGender>(selectedGender);

    useEffect(() => {
        selectedGenderRef.current = selectedGender;
    }, [selectedGender]);

    useEffect(() => {
        let cancelled = false;

        const initLandmarker = async () => {
            try {
                const vision = await FilesetResolver.forVisionTasks(
                    '/mediapipe/wasm'
                );
                const landmarker = await HandLandmarker.createFromOptions(vision, {
                    baseOptions: {
                        modelAssetPath:
                            'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
                        delegate: 'CPU',
                    },
                    runningMode: 'IMAGE',
                    numHands: 1,
                    minHandDetectionConfidence: 0.4,
                    minHandPresenceConfidence: 0.4,
                });

                if (cancelled) {
                    landmarker.close();
                    return;
                }
                handLandmarkerRef.current = landmarker;
                setIsModelReady(true);
            } catch (err) {
                console.error('HandLandmarker init error:', err);
                if (!cancelled) {
                    setError('Failed to load hand detection model. Check your internet connection and refresh.');
                }
            }
        };

        initLandmarker();

        return () => {
            cancelled = true;
            handLandmarkerRef.current?.close();
            handLandmarkerRef.current = null;
        };
    }, []);

    const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = (event) => {
                setImageSrc(event.target?.result as string);
                setAnalysisResult(null);
                setError(null);
            };
            reader.readAsDataURL(file);
        }
    };

    const processImage = async () => {
        if (!imageRef.current) return;
        if (!handLandmarkerRef.current) {
            setError('Hand detection model is still loading. Please wait a second and try again.');
            return;
        }

        setIsProcessing(true);
        setError(null);

        try {
            const img = imageRef.current;
            if (!img.complete || img.naturalWidth === 0) {
                throw new Error('Image is not finished loading.');
            }

            const results = handLandmarkerRef.current.detect(img);
            const canvas = canvasRef.current;
            const ctx = canvas?.getContext('2d');

            if (!canvas || !ctx) {
                throw new Error('Could not access preview canvas.');
            }

            canvas.width = img.naturalWidth;
            canvas.height = img.naturalHeight;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

            if (results.landmarks && results.landmarks.length > 0) {
                const landmarks = results.landmarks[0];

                // Draw connections
                ctx.strokeStyle = '#C9A668';
                ctx.lineWidth = Math.max(2, canvas.width / 250);
                for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
                    const start = landmarks[startIdx];
                    const end = landmarks[endIdx];
                    ctx.beginPath();
                    ctx.moveTo(start.x * canvas.width, start.y * canvas.height);
                    ctx.lineTo(end.x * canvas.width, end.y * canvas.height);
                    ctx.stroke();
                }

                // Draw landmarks
                ctx.fillStyle = '#E8E8EA';
                const radius = Math.max(3, canvas.width / 200);
                for (const lm of landmarks) {
                    ctx.beginPath();
                    ctx.arc(lm.x * canvas.width, lm.y * canvas.height, radius, 0, 2 * Math.PI);
                    ctx.fill();
                }

                const result = analyzeHand(landmarks, canvas.width, canvas.height);
                result.gender = selectedGenderRef.current;
                setAnalysisResult(result);
            } else {
                setError('No hand detected. Please try a clearer, brighter photo with your hand flat.');
            }
        } catch (err) {
            console.error('Processing error:', err);
            setError('Failed to process image. Please try again.');
        } finally {
            setIsProcessing(false);
        }
    };

    const handleRetake = () => {
        setImageSrc(null);
        setAnalysisResult(null);
        setError(null);
    };

    const handleComplete = () => {
        if (analysisResult) {
            // Map 'xs' | 's' | 'm' | 'l' | 'xl' to a ring size or pass the raw result
            // For now, let's pass the whole result object
            onComplete(analysisResult);
        }
    };

    return (
        <div className="min-h-screen w-full bg-midnight-600 relative overflow-hidden flex flex-col">
            {/* Background Elements */}
            <div className="absolute top-0 left-0 w-full h-full overflow-hidden pointer-events-none">
                <div className="absolute top-[-10%] right-[-10%] w-[600px] h-[600px] bg-bronze-500/10 rounded-full blur-[120px]"></div>
                <div className="absolute bottom-[-10%] left-[-10%] w-[500px] h-[500px] bg-indigo-500/10 rounded-full blur-[100px]"></div>
                <div className="absolute inset-0 opacity-20 mix-blend-overlay"></div>
            </div>

            <div className="relative z-10 container mx-auto px-4 md:px-6 py-8 md:py-12 flex-grow flex flex-col max-w-4xl">
                {/* Header */}
                <div className="flex items-center gap-4 mb-8 relative z-50">
                    <button
                        onClick={onBack}
                        className="flex items-center justify-center w-12 h-12 rounded-full bg-white/5 border border-white/10 hover:bg-white/10 hover:border-white/20 transition-all duration-300 group pointer-events-auto cursor-pointer"
                        aria-label="Go back"
                        type="button"
                    >
                        <ArrowLeftIcon className="h-5 w-5 text-silver-300 group-hover:text-white group-hover:-translate-x-0.5 transition-all" />
                    </button>
                    <div>
                        <h1 className="font-display text-3xl md:text-4xl text-white mb-1">Upload Photo</h1>
                        <p className="text-silver-400 text-base">Upload a photo of your hand for AI sizing</p>
                    </div>
                </div>

                <div className="flex-grow flex flex-col items-center justify-center">
                    {!imageSrc ? (
                        <Card className="w-full max-w-xl p-8 flex flex-col items-center text-center border-dashed border-2 border-white/20 hover:border-bronze-400/50 transition-colors cursor-pointer"
                            onClick={() => fileInputRef.current?.click()}>
                            <div className="w-20 h-20 rounded-full bg-white/5 flex items-center justify-center mb-6">
                                <UploadIcon className="w-10 h-10 text-silver-400" />
                            </div>
                            <h3 className="text-2xl font-display text-white mb-2">Upload a Photo</h3>
                            <p className="text-silver-400 mb-8 max-w-sm">
                                Select a clear photo of your hand. Ensure your hand is flat and fingers are slightly spread.
                            </p>
                            <div className="flex justify-center w-full">
                                <Button variant="primary" className="pointer-events-none">
                                    Select Photo
                                </Button>
                            </div>
                            <input
                                type="file"
                                ref={fileInputRef}
                                onChange={handleFileChange}
                                accept="image/*"
                                className="hidden"
                            />
                        </Card>
                    ) : (
                        <div className="w-full max-w-2xl flex flex-col gap-6">
                            <div className="relative rounded-2xl overflow-hidden bg-black/40 border border-white/10 aspect-[4/3]">
                                <img
                                    ref={imageRef}
                                    src={imageSrc}
                                    alt="Uploaded hand"
                                    className={`absolute inset-0 w-full h-full object-contain ${analysisResult ? 'hidden' : ''}`}
                                />
                                <canvas
                                    ref={canvasRef}
                                    width={800} // Set a default width, will be scaled by CSS
                                    height={600}
                                    className={`absolute inset-0 w-full h-full object-contain ${!analysisResult ? 'hidden' : ''}`}
                                />

                                {isProcessing && (
                                    <div className="absolute inset-0 bg-black/60 backdrop-blur-sm flex flex-col items-center justify-center z-20">
                                        <div className="w-12 h-12 border-4 border-bronze-400/30 border-t-bronze-400 rounded-full animate-spin mb-4"></div>
                                        <p className="text-white font-medium">Analyzing Hand...</p>
                                    </div>
                                )}
                            </div>

                            {error && (
                                <div className="p-4 bg-red-500/10 border border-red-500/30 rounded-lg flex items-center gap-3 text-red-200">
                                    <AlertTriangleIcon className="w-5 h-5 flex-shrink-0" />
                                    <p>{error}</p>
                                </div>
                            )}

                            {!analysisResult ? (
                                <div className="flex flex-col gap-4">
                                    <div className="flex justify-center gap-4 p-4 bg-white/5 rounded-xl border border-white/10">
                                        <span className="text-silver-400 flex items-center">Gender:</span>
                                        {(['female', 'male', 'child'] as HandGender[]).map(g => (
                                            <button
                                                key={g}
                                                onClick={() => setSelectedGender(g)}
                                                className={`px-4 py-1.5 rounded-md text-sm font-medium transition-all ${selectedGender === g ? 'bg-bronze-400 text-white shadow-lg' : 'text-silver-400 hover:text-white hover:bg-white/10'}`}
                                            >
                                                {g.charAt(0).toUpperCase() + g.slice(1)}
                                            </button>
                                        ))}
                                    </div>
                                    <div className="flex gap-4">
                                        <Button variant="secondary" onClick={handleRetake} className="flex-1">
                                            Choose Different Photo
                                        </Button>
                                        <Button variant="primary" onClick={processImage} className="flex-1" isLoading={isProcessing} disabled={!isModelReady}>
                                            {isModelReady ? 'Analyze Photo' : 'Loading Model...'}
                                        </Button>
                                    </div>
                                </div>
                            ) : (
                                <div className="bg-white/5 border border-white/10 rounded-xl p-6">
                                    <div className="flex items-center gap-3 mb-4 text-success">
                                        <CheckCircleIcon className="w-6 h-6" />
                                        <h3 className="text-xl font-display text-white">Analysis Complete</h3>
                                    </div>
                                    <p className="text-silver-300 mb-6">
                                        We've analyzed your hand structure. Based on the measurements, we've estimated your size.
                                    </p>
                                    <div className="flex gap-4">
                                        <Button variant="secondary" onClick={handleRetake} className="flex-1">
                                            <RefreshCwIcon className="w-4 h-4 mr-2" /> Try Again
                                        </Button>
                                        <Button variant="primary" onClick={handleComplete} className="flex-1">
                                            View Results
                                        </Button>
                                    </div>
                                </div>
                            )}
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
};
