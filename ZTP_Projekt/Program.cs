using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
class Program
{
    static void Main(string[] args)
    {
        Console.WriteLine("=== OBLICZENIA RÓWNOLEGŁE NA GPU (CUDA) ===");

        // 1. Inicjalizacja kontekstu ILGPU dla CUDA
        try
        {
            using var context = Context.Create(builder => builder.Cuda());
            using var accelerator = context.GetCudaDevice(0).CreateAccelerator(context);

            Console.WriteLine($"Wykryto urządzenie: {accelerator.Name}");
            Console.WriteLine($"Pamięć VRAM: {accelerator.MemorySize / 1024 / 1024} MB");

            // Rozmiary danych do testu (w Megabajtach)
            // Testowanie od małych (1MB) do dużych (250MB), w celu znalazienia granicy opłacalności
            int[] sizesMB = { 1, 10, 50, 100, 250 };

            Console.WriteLine("\nRozpoczynam testy wydajności...");
            Console.WriteLine("---------------------------------------------------------------");
            Console.WriteLine($"| {"Rozmiar (MB)",-12} | {"CPU (ms)",-10} | {"GPU (ms)",-10} | {"Przyspieszenie",-14} |");
            Console.WriteLine("---------------------------------------------------------------");

            // --- ROZGRZEWKA ---
            // Pierwsze uruchomienie kernela GPU zawsze trwa długo (kompilacja JIT).
            // Wykonywanie "pustego przebiegu" na małych danych, żeby nie psuć pomiarów.
            RunGpuTest(accelerator, new byte[1024]);

            foreach (var sizeMB in sizesMB)
            {
                int byteCount = sizeMB * 1024 * 1024;
                byte[] dataCPU = new byte[byteCount];
                byte[] dataGPU = new byte[byteCount];

                // Wypełnienie losowymi danymi
                new Random().NextBytes(dataCPU);
                Array.Copy(dataCPU, dataGPU, dataCPU.Length);

                // --- TEST CPU ---
                var swCpu = Stopwatch.StartNew();
                RunCpuTest(dataCPU);
                swCpu.Stop();

                // --- TEST GPU ---
                var swGpu = Stopwatch.StartNew();
                RunGpuTest(accelerator, dataGPU);
                swGpu.Stop();

                // Wyniki
                double speedup = (double)swCpu.ElapsedMilliseconds / swGpu.ElapsedMilliseconds;

                Console.WriteLine($"| {sizeMB,-12} | {swCpu.ElapsedMilliseconds,-10} | {swGpu.ElapsedMilliseconds,-10} | {speedup,-14:F2}x |");
            }
            Console.WriteLine("---------------------------------------------------------------");
        }
        catch (Exception ex)
        {
            Console.WriteLine("\nBŁĄD CUDA: Nie wykryto karty NVIDIA lub brak sterowników.");
            Console.WriteLine("Treść błędu: " + ex.Message);
        }

        Console.WriteLine("\nNaciśnij ENTER, aby zakończyć.");
        Console.ReadLine();
    }

    // --- LOGIKA DLA CPU ---
    static void RunCpuTest(byte[] data)
    {
        for (int i = 0; i < data.Length; i++)
        {
            // Prosta inwersja: 255 - x
            data[i] = (byte)(255 - data[i]);
        }
    }

    // --- LOGIKA DLA GPU ---
    static void RunGpuTest(Accelerator accelerator, byte[] data)
    {
        // 1. Załadowanie kernela (funkcja GPU)
        // AutoGroupedStreamKernel automatycznie zarządza wątkami
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>>(MyGpuKernel);

        // 2. Alokacja pamięci na karcie graficznej (VRAM)
        using var deviceBuffer = accelerator.Allocate1D<byte>(data.Length);

        // 3. Kopiowanie danych: RAM -> VRAM
        deviceBuffer.CopyFromCPU(data);

        // 4. Uruchomienie obliczeń
        kernel((int)deviceBuffer.Length, deviceBuffer.View);

        // 5. Synchronizacja
        accelerator.Synchronize();

        // 6. Kopiowanie wyników: VRAM -> RAM
        deviceBuffer.CopyToCPU(data);
    }

    // --- KERNEL (Kod wykonywany na karcie graficznej) ---
    // Ta funkcja wykonuje się RÓWNOLEGLE dla każdego bajtu
    static void MyGpuKernel(Index1D index, ArrayView<byte> view)
    {
        view[index] = (byte)(255 - view[index]);
    }
}