import React, { useRef, useMemo } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Float, Stars, Text } from '@react-three/drei';
import * as THREE from 'three';

// A dynamic DNA Strand component
const DNAStrand = ({ prediction, confidence }) => {
  const group = useRef();
  
  // Base properties based on prediction state
  const isHealthy = !prediction || prediction === "Healthy";
  const color1 = prediction ? (confidence > 0.7 ? '#ff4b4b' : '#ffaa00') : '#4deeea';
  const color2 = prediction ? '#cc0000' : '#74ee15';
  
  // Rotation speed based on confidence
  const speed = prediction ? 1 + (confidence * 2) : 0.5;

  useFrame((state) => {
    const t = state.clock.getElapsedTime();
    group.current.rotation.y = t * speed * 0.2;
    if (prediction) {
      // Add some erratic movement if disease predicted
      group.current.position.y = Math.sin(t * speed) * 0.1;
      group.current.position.x = Math.cos(t * speed * 1.5) * 0.05;
    } else {
      // Smooth float when healthy/idle
      group.current.position.y = Math.sin(t * 0.5) * 0.2;
      group.current.position.x = 0;
    }
  });

  const numPairs = 20;
  const radius = 2;
  const spacing = 0.6;

  // Generate DNA structure
  const dnaStrand = useMemo(() => {
    const instances = [];
    for (let i = 0; i < numPairs; i++) {
      const y = (i - numPairs / 2) * spacing;
      const angle = i * 0.4;
      const x1 = Math.cos(angle) * radius;
      const z1 = Math.sin(angle) * radius;
      const x2 = Math.cos(angle + Math.PI) * radius;
      const z2 = Math.sin(angle + Math.PI) * radius;

      instances.push({ x1, z1, x2, z2, y, angle });
    }
    return instances;
  }, []);

  return (
    <group ref={group}>
      {dnaStrand.map((pair, i) => (
        <group key={i} position={[0, pair.y, 0]}>
          {/* Backbone 1 */}
          <mesh position={[pair.x1, 0, pair.z1]}>
            <sphereGeometry args={[0.3, 16, 16]} />
            <meshStandardMaterial color={color1} emissive={color1} emissiveIntensity={0.5} roughness={0.2} metalness={0.8} />
          </mesh>
          
          {/* Backbone 2 */}
          <mesh position={[pair.x2, 0, pair.z2]}>
            <sphereGeometry args={[0.3, 16, 16]} />
            <meshStandardMaterial color={color2} emissive={color2} emissiveIntensity={0.5} roughness={0.2} metalness={0.8} />
          </mesh>

          {/* Connecting bridge */}
          <mesh rotation={[0, -pair.angle, Math.PI / 2]}>
            <cylinderGeometry args={[0.08, 0.08, radius * 2, 8]} />
            <meshStandardMaterial color="#ffffff" transparent opacity={0.3} />
          </mesh>
        </group>
      ))}
    </group>
  );
};

// Particles floating in background
const Particles = ({ count = 200, prediction }) => {
  const mesh = useRef();
  
  const dummy = useMemo(() => new THREE.Object3D(), []);
  
  const particles = useMemo(() => {
    const temp = [];
    for (let i = 0; i < count; i++) {
      const t = Math.random() * 100;
      const factor = 20 + Math.random() * 100;
      const speed = 0.01 + Math.random() / 200;
      const xFactor = -50 + Math.random() * 100;
      const yFactor = -50 + Math.random() * 100;
      const zFactor = -50 + Math.random() * 100;
      temp.push({ t, factor, speed, xFactor, yFactor, zFactor, mx: 0, my: 0 });
    }
    return temp;
  }, [count]);

  useFrame(() => {
    particles.forEach((particle, i) => {
      let { t, factor, speed, xFactor, yFactor, zFactor } = particle;
      t = particle.t += speed / 2;
      const a = Math.cos(t) + Math.sin(t * 1) / 10;
      const b = Math.sin(t) + Math.cos(t * 2) / 10;
      const s = Math.cos(t);
      
      dummy.position.set(
        (particle.mx / 10) * a + xFactor + Math.cos((t / 10) * factor) + (Math.sin(t * 1) * factor) / 10,
        (particle.my / 10) * b + yFactor + Math.sin((t / 10) * factor) + (Math.cos(t * 2) * factor) / 10,
        (particle.my / 10) * b + zFactor + Math.cos((t / 10) * factor) + (Math.sin(t * 3) * factor) / 10
      );
      dummy.scale.set(s, s, s);
      dummy.rotation.set(s * 5, s * 5, s * 5);
      dummy.updateMatrix();
      
      mesh.current.setMatrixAt(i, dummy.matrix);
    });
    mesh.current.instanceMatrix.needsUpdate = true;
  });

  const particleColor = prediction ? '#ff4b4b' : '#4deeea';

  return (
    <instancedMesh ref={mesh} args={[null, null, count]}>
      <octahedronGeometry args={[0.2, 0]} />
      <meshStandardMaterial color={particleColor} emissive={particleColor} emissiveIntensity={0.5} transparent opacity={0.6} />
    </instancedMesh>
  );
};


export default function Medical3DScene({ prediction, confidence }) {
  return (
    <div className="scene-container">
      <Canvas camera={{ position: [0, 0, 15], fov: 45 }}>
        <color attach="background" args={['#0a0f1a']} />
        
        <ambientLight intensity={0.5} />
        <spotLight position={[10, 10, 10]} angle={0.15} penumbra={1} intensity={2} />
        <pointLight position={[-10, -10, -10]} intensity={1} color="#4deeea" />
        
        <Stars radius={100} depth={50} count={5000} factor={4} saturation={0} fade speed={1} />
        
        <Float speed={1.5} rotationIntensity={0.5} floatIntensity={2}>
          <DNAStrand prediction={prediction} confidence={confidence} />
        </Float>
        
        <Particles count={150} prediction={prediction} />
        
        <OrbitControls 
          enableZoom={false} 
          enablePan={false}
          autoRotate={!prediction}
          autoRotateSpeed={0.5}
        />
        
        {/* Floating text behind the DNA when there's a prediction */}
        {prediction && (
          <Text
            position={[0, 0, -5]}
            fontSize={3}
            color="rgba(255, 255, 255, 0.1)"
            anchorX="center"
            anchorY="middle"
          >
            {prediction.toUpperCase()}
          </Text>
        )}
      </Canvas>
    </div>
  );
}
