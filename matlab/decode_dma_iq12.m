function [iq, iSample, qSample] = decode_dma_iq12(words)
%DECODE_DMA_IQ12 Decode [I11:0,0000,Q11:0,0000] uint32 DMA words.

words = uint32(words(:));
iRaw = bitand(bitshift(words, -20), uint32(4095));
qRaw = bitand(bitshift(words, -4), uint32(4095));

iSample = double(iRaw);
qSample = double(qRaw);
iSample(iSample >= 2048) = iSample(iSample >= 2048) - 4096;
qSample(qSample >= 2048) = qSample(qSample >= 2048) - 4096;

iq = iSample + 1j*qSample;
end
