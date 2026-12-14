// ============================================================================
// NateZeeLauncher.cs - Nate Zee launcher. Modified 2026 from the launcher by Moriz Brasco (GPL-3.0).
// Native C# WinForms (.NET 4.8, 0 WebView2/Electron, ~145 KB single .exe)
// Clean gamer-first UX: Play, Settings (Auto-Save), Logs
// ============================================================================
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Nate Zee Launcher")]
[assembly: AssemblyProduct("Nate Zee")]
[assembly: AssemblyVersion("0.1.0.0")]
[assembly: AssemblyFileVersion("0.1.0.0")]

namespace NateZee
{
    static class Program
    {
        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        [STAThread]
        static void Main()
        {
            try { SetProcessDPIAware(); } catch { }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new LauncherForm());
        }
    }

    // ========================================================================
    // Native Win32 / DXGI / DWM Interop
    // ========================================================================
    static class NativeApi
    {
        [DllImport("dwmapi.dll")]
        private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);

        [DllImport("uxtheme.dll", CharSet = CharSet.Unicode)]
        private static extern int SetWindowTheme(IntPtr hWnd, string pszSubAppName, string pszSubIdList);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        private static extern IntPtr SendMessage(IntPtr hWnd, int msg, IntPtr wParam, string lParam);

        public static void SetTitleBarTheme(IntPtr hwnd, bool dark)
        {
            if (hwnd == IntPtr.Zero) return;
            int val = dark ? 1 : 0;
            try
            {
                if (DwmSetWindowAttribute(hwnd, 20, ref val, sizeof(int)) != 0)
                    DwmSetWindowAttribute(hwnd, 19, ref val, sizeof(int));
            }
            catch { }
        }

        public static void SetDarkScrollbar(IntPtr hwnd, bool dark)
        {
            if (hwnd == IntPtr.Zero) return;
            try { SetWindowTheme(hwnd, dark ? "DarkMode_Explorer" : "Explorer", null); } catch { }
        }

        public static void SetCueBanner(TextBox tb, string placeholder)
        {
            if (tb == null || !tb.IsHandleCreated) return;
            try { SendMessage(tb.Handle, 0x1501, (IntPtr)1, placeholder); } catch { }
        }

        [DllImport("kernel32.dll")]
        private static extern bool SetProcessWorkingSetSize(IntPtr proc, IntPtr min, IntPtr max);

        public static void TrimWorkingSet()
        {
            try
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
                SetProcessWorkingSetSize(Process.GetCurrentProcess().Handle, (IntPtr)(-1), (IntPtr)(-1));
            }
            catch { }
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
        public struct MEMORYSTATUSEX
        {
            public uint dwLength, dwMemoryLoad;
            public ulong ullTotalPhys, ullAvailPhys, ullTotalPageFile, ullAvailPageFile, ullTotalVirtual, ullAvailVirtual, ullAvailExtendedVirtual;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
        public static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

        public static MEMORYSTATUSEX GetMemoryStatus()
        {
            MEMORYSTATUSEX ms = new MEMORYSTATUSEX { dwLength = (uint)Marshal.SizeOf(typeof(MEMORYSTATUSEX)) };
            GlobalMemoryStatusEx(ref ms);
            return ms;
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        public struct DEVMODEW
        {
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string dmDeviceName;
            public ushort dmSpecVersion, dmDriverVersion, dmSize, dmDriverExtra;
            public uint dmFields;
            public int dmPositionX, dmPositionY;
            public uint dmDisplayOrientation, dmDisplayFixedOutput;
            public short dmColor, dmDuplex, dmYResolution, dmTTOption, dmCollate;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string dmFormName;
            public ushort dmLogPixels;
            public uint dmBitsPerPel, dmPelsWidth, dmPelsHeight, dmDisplayFlags, dmDisplayFrequency;
            public uint dmICMMethod, dmICMIntent, dmMediaType, dmDitherType, dmReserved1, dmReserved2, dmPanningWidth, dmPanningHeight;
        }

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        private static extern bool EnumDisplaySettingsW(string lpszDeviceName, int iModeNum, ref DEVMODEW lpDevMode);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        private static extern int ChangeDisplaySettingsExW(string lpszDeviceName, ref DEVMODEW lpDevMode, IntPtr hwnd, uint dwflags, IntPtr lParam);

        public static int GetCurrentHz()
        {
            DEVMODEW dm = new DEVMODEW { dmSize = (ushort)Marshal.SizeOf(typeof(DEVMODEW)) };
            return EnumDisplaySettingsW(null, -1, ref dm) ? (int)dm.dmDisplayFrequency : 60;
        }

        public static Size GetCurrentResolution()
        {
            DEVMODEW dm = new DEVMODEW { dmSize = (ushort)Marshal.SizeOf(typeof(DEVMODEW)) };
            if (EnumDisplaySettingsW(null, -1, ref dm) && dm.dmPelsWidth > 0 && dm.dmPelsHeight > 0)
                return new Size((int)dm.dmPelsWidth, (int)dm.dmPelsHeight);
            Rectangle b = Screen.PrimaryScreen.Bounds;
            return new Size(b.Width, b.Height);
        }

        [DllImport("user32.dll", CharSet = CharSet.Unicode, EntryPoint = "ChangeDisplaySettingsExW")]
        private static extern int ResetDisplaySettingsExW(string lpszDeviceName, IntPtr lpDevMode, IntPtr hwnd, uint dwflags, IntPtr lParam);

        // Temporary main monitor mode (CDS_FULLSCREEN: never saved, Windows itself undoes it if the launcher dies).
        // Takes the highest refresh rate that shows every frame for the same time, else the highest there is.
        public static bool SetTempMode(uint w, uint h, int shownFps)
        {
            uint best = 0, bestEven = 0;
            for (int i = 0; ; i++)
            {
                DEVMODEW m = new DEVMODEW { dmSize = (ushort)Marshal.SizeOf(typeof(DEVMODEW)) };
                if (!EnumDisplaySettingsW(null, i, ref m)) break;
                if (m.dmPelsWidth != w || m.dmPelsHeight != h || m.dmBitsPerPel != 32) continue;
                best = Math.Max(best, m.dmDisplayFrequency);
                if (shownFps > 0 && m.dmDisplayFrequency % shownFps == 0) bestEven = Math.Max(bestEven, m.dmDisplayFrequency);
            }
            if (best == 0) return false;
            DEVMODEW dm = new DEVMODEW { dmSize = (ushort)Marshal.SizeOf(typeof(DEVMODEW)) };
            if (!EnumDisplaySettingsW(null, -1, ref dm)) return false;
            dm.dmPelsWidth = w; dm.dmPelsHeight = h; dm.dmDisplayFrequency = bestEven != 0 ? bestEven : best;
            dm.dmFields = 0x00080000 | 0x00100000 | 0x00400000;
            return ChangeDisplaySettingsExW(null, ref dm, IntPtr.Zero, 0x00000004, IntPtr.Zero) == 0;
        }

        // Back to the mode saved in Windows.
        public static void RestoreSavedMode() { ResetDisplaySettingsExW(null, IntPtr.Zero, IntPtr.Zero, 0, IntPtr.Zero); }

        public static bool SetTempHz(uint targetHz)
        {
            DEVMODEW dm = new DEVMODEW { dmSize = (ushort)Marshal.SizeOf(typeof(DEVMODEW)) };
            if (!EnumDisplaySettingsW(null, -1, ref dm)) return false;
            dm.dmDisplayFrequency = targetHz;
            dm.dmFields = 0x00400000;
            return ChangeDisplaySettingsExW(null, ref dm, IntPtr.Zero, 0x00000004, IntPtr.Zero) == 0;
        }

        public static void RestoreDefaultHz()
        {
            DEVMODEW dm = new DEVMODEW();
            ChangeDisplaySettingsExW(null, ref dm, IntPtr.Zero, 0, IntPtr.Zero);
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        private struct DXGI_ADAPTER_DESC1
        {
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string Description;
            public uint VendorId, DeviceId, SubSysId, Revision;
            public UIntPtr DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
            public ulong AdapterLuid;
            public uint Flags;
        }

        [DllImport("dxgi.dll")]
        private static extern int CreateDXGIFactory1(ref Guid riid, out IntPtr ppFactory);

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        private delegate int EnumAdapters1Delegate(IntPtr factory, uint index, out IntPtr adapter);

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        private delegate int GetDesc1Delegate(IntPtr adapter, out DXGI_ADAPTER_DESC1 desc);

        public class GpuInfo
        {
            public string Name = "Unknown GPU";
            public uint VendorId = 0;
            public ulong VramBytes = 0;
            public double VramGB { get { return VramBytes / (1024.0 * 1024.0 * 1024.0); } }
            public bool IsNvidia { get { return VendorId == 0x10DE; } }
            public bool IsNvidiaAdaOrNewer
            {
                get
                {
                    if (!IsNvidia || string.IsNullOrEmpty(Name)) return false;
                    return Regex.IsMatch(Name, @"\bRTX\s*(?:40|50|60)\d{2}\b|\bAda\b|\bBlackwell\b", RegexOptions.IgnoreCase);
                }
            }
            public bool IsLowVram { get { return VramBytes > 0 && VramBytes <= 6800UL * 1024UL * 1024UL; } }
            // Cards sold as 12 GB or more (Windows reports a little less).
            public bool IsHighVram { get { return VramBytes >= 11000UL * 1024UL * 1024UL; } }
        }

        public static GpuInfo DetectPrimaryGpu()
        {
            GpuInfo best = new GpuInfo();
            Guid iidFactory1 = new Guid("770aae78-f26f-4dba-a829-253c83d1b387");
            IntPtr factory = IntPtr.Zero;
            try
            {
                if (CreateDXGIFactory1(ref iidFactory1, out factory) != 0 || factory == IntPtr.Zero) return best;
                IntPtr vtbl = Marshal.ReadIntPtr(factory);
                EnumAdapters1Delegate enumAdapters = (EnumAdapters1Delegate)Marshal.GetDelegateForFunctionPointer(Marshal.ReadIntPtr(vtbl, 12 * IntPtr.Size), typeof(EnumAdapters1Delegate));
                for (uint i = 0; i < 16; i++)
                {
                    IntPtr adapter = IntPtr.Zero;
                    if (enumAdapters(factory, i, out adapter) != 0 || adapter == IntPtr.Zero) break;
                    try
                    {
                        IntPtr aVtbl = Marshal.ReadIntPtr(adapter);
                        GetDesc1Delegate getDesc = (GetDesc1Delegate)Marshal.GetDelegateForFunctionPointer(Marshal.ReadIntPtr(aVtbl, 10 * IntPtr.Size), typeof(GetDesc1Delegate));
                        DXGI_ADAPTER_DESC1 desc;
                        if (getDesc(adapter, out desc) == 0 && (desc.Flags & 2) == 0)
                        {
                            ulong vram = desc.DedicatedVideoMemory.ToUInt64();
                            if (vram > best.VramBytes || (best.VramBytes == 0 && !string.IsNullOrEmpty(desc.Description)))
                            {
                                best.Name = (desc.Description ?? "GPU").Trim();
                                best.VendorId = desc.VendorId;
                                best.VramBytes = vram;
                            }
                        }
                    }
                    finally { Marshal.Release(adapter); }
                }
            }
            catch { }
            finally { if (factory != IntPtr.Zero) Marshal.Release(factory); }
            return best;
        }
    }

    // ========================================================================
    // Midnight & Blue Palette (Dark & Light)
    // ========================================================================
    class Palette
    {
        public bool IsDark;
        public Color Bg, BgElevated, Surface, SurfaceHover, Border, BorderStrong;
        public Color Fg, FgMuted, FgSubtle, Accent, AccentHover, AccentLight, AccentDark, AccentFg, Ok, Warn, Danger;

        public static Palette Dark()
        {
            return new Palette
            {
                IsDark = true,
                Bg = Color.FromArgb(9, 12, 18),
                BgElevated = Color.FromArgb(15, 20, 30),
                Surface = Color.FromArgb(23, 30, 44),
                SurfaceHover = Color.FromArgb(32, 42, 61),
                Border = Color.FromArgb(33, 43, 61),
                BorderStrong = Color.FromArgb(45, 84, 148),
                Fg = Color.FromArgb(244, 247, 252),
                FgMuted = Color.FromArgb(156, 168, 188),
                FgSubtle = Color.FromArgb(98, 111, 133),
                Accent = Color.FromArgb(37, 99, 235),
                AccentHover = Color.FromArgb(59, 126, 246),
                AccentLight = Color.FromArgb(96, 165, 250),
                AccentDark = Color.FromArgb(29, 68, 176),
                AccentFg = Color.FromArgb(255, 255, 255),
                Ok = Color.FromArgb(74, 222, 128),
                Warn = Color.FromArgb(251, 191, 36),
                Danger = Color.FromArgb(239, 68, 68)
            };
        }

        public static Palette Light()
        {
            return new Palette
            {
                IsDark = false,
                Bg = Color.FromArgb(244, 247, 251),
                BgElevated = Color.FromArgb(255, 255, 255),
                Surface = Color.FromArgb(232, 238, 247),
                SurfaceHover = Color.FromArgb(219, 228, 242),
                Border = Color.FromArgb(209, 219, 234),
                BorderStrong = Color.FromArgb(140, 171, 220),
                Fg = Color.FromArgb(15, 21, 32),
                FgMuted = Color.FromArgb(80, 93, 114),
                FgSubtle = Color.FromArgb(125, 138, 158),
                Accent = Color.FromArgb(29, 85, 214),
                AccentHover = Color.FromArgb(24, 71, 184),
                AccentLight = Color.FromArgb(37, 99, 235),
                AccentDark = Color.FromArgb(22, 58, 148),
                AccentFg = Color.FromArgb(255, 255, 255),
                Ok = Color.FromArgb(22, 163, 74),
                Warn = Color.FromArgb(180, 118, 8),
                Danger = Color.FromArgb(220, 38, 38)
            };
        }
    }

    // ========================================================================
    // Verified settings.ini Definitions (matches crates/natezee-game/src/settings.rs)
    // ========================================================================
    class SettingDef
    {
        public string Key, Label, About, Category;
        public string[] Choices;
        public SettingDef(string key, string label, string about, string category, string[] choices)
        {
            Key = key; Label = label; About = about; Category = category; Choices = choices;
        }
    }

    static class SettingsCatalog
    {
        private static readonly string[] QUALITY = { "default", "low", "medium", "high", "ultra" };
        private static readonly string[] SWITCH = { "default", "off", "on" };
        private static readonly string[] DIST = { "default", "0.25", "0.5", "0.75", "1", "1.5", "2", "4" };
        private static readonly string[] Z3 = { "default", "0", "1", "2", "3" };

        public static readonly Dictionary<string, string> RenamedKeys = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            { "lod_scale", "object_detail_distance" }, { "tex_lod_scale_global", "texture_distance_all" },
            { "tex_lod_scale_mat_high", "texture_distance_high_mat" }, { "tex_lod_scale_mat_med", "texture_distance_medium_mat" },
            { "tex_lod_scale_mat_low", "texture_distance_low_mat" }, { "tex_lod_scale_buildings", "texture_distance_buildings" },
            { "tex_lod_scale_objects", "texture_distance_objects" }, { "tex_lod_scale_hd", "texture_distance_hd_models" },
            { "tex_lod_scale_orphan_hd", "texture_distance_lone_hd" }, { "tex_lod_scale_lod", "texture_distance_distant" },
            { "tex_lod_scale_slod1", "texture_distance_far_1" }, { "tex_lod_scale_slod2", "texture_distance_far_2" },
            { "tex_lod_scale_slod3", "texture_distance_far_3" }, { "tex_lod_scale_slod4", "texture_distance_far_4" },
            { "max_tex_upgrades_per_frame", "texture_upgrades_a_frame" }, { "decoration_resolution_shift", "decoration_texture_shift" },
            { "manual_mip_bias", "texture_level_bias" }, { "ped_max_texture_quality", "people_texture_limit" },
            { "ped_prop_max_texture_quality", "people_props_texture_limit" }, { "vehicle_max_texture_quality", "vehicle_texture_limit" },
            { "weapon_max_texture_quality", "weapon_texture_limit" }
        };

        // Main Graphics tab: clean everyday player settings
        public static readonly SettingDef[] MainGraphicsDefs = new SettingDef[]
        {
            new SettingDef("texture_detail", "Texture Detail", "Lower steps reduce texture VRAM usage.", "Graphics", new[] { "default", "full", "1 level down", "2 levels down" }),
            new SettingDef("directional_shadow_quality", "Sun Shadows", "Primary sunlight shadow quality.", "Graphics", QUALITY),
            new SettingDef("shadow_soft_shadows", "Soft Shadows", "Shadow edge softness.", "Graphics", QUALITY),
            new SettingDef("local_shadow_quality", "Local Shadows", "Shadows from street and interior lights.", "Graphics", QUALITY),
            new SettingDef("global_illumination_quality", "Global Illumination", "Indirect bounced lighting quality.", "Graphics", QUALITY),
            new SettingDef("reflection_quality", "Reflections", "Environment and ray-traced reflections.", "Graphics", QUALITY),
            new SettingDef("volumetrics_quality", "Volumetrics", "Fog, clouds, and light shafts.", "Graphics", QUALITY),
            new SettingDef("water_quality", "Water Quality", "Ocean and water surface rendering.", "Graphics", QUALITY),
            new SettingDef("particle_quality", "Particles", "Smoke, sparks, and weather particles.", "Graphics", QUALITY),
            new SettingDef("object_detail_distance", "Object Detail Distance", "Draw distance for world detail.", "Graphics", DIST),
            new SettingDef("crowd_density", "Crowd Density", "Fewer people = less CPU load. Also live in F10.", "Graphics", new[] { "default", "0%", "10%", "25%", "40%", "50%", "65%", "75%", "85%", "100%", "125%", "150%" }),
            new SettingDef("traffic_density", "Traffic Density", "Fewer cars = less CPU load. Also live in F10.", "Graphics", new[] { "default", "0%", "10%", "25%", "40%", "50%", "65%", "75%", "85%", "100%", "125%", "150%" }),
            new SettingDef("depth_of_field", "Depth of Field", "Off keeps everything in focus. Needs a restart.", "Graphics", SWITCH),
            new SettingDef("heat_haze", "Heat Haze", "Off removes the heat shimmer. Needs a restart.", "Graphics", SWITCH),
            new SettingDef("grass_lod", "Grass Distance", "Draw distance for grass foliage.", "Graphics", DIST),
            new SettingDef("motion_blur", "Motion Blur", "Camera and movement motion blur.", "Graphics", SWITCH),
            new SettingDef("exposure", "Exposure (EV)", "Brightness adjustment in stops.", "Graphics", new[] { "default", "-2.0", "-1.5", "-1.0", "-0.75", "-0.5", "-0.25", "0.0", "+0.25", "+0.5", "+0.75", "+1.0", "+1.5", "+2.0" }),
            new SettingDef("gamma", "Gamma", "Display gamma (default 15).", "Graphics", new[] { "default", "0","1","2","3","4","5","6","7","8","9","10","11","12","13","14","15","16","17","18","19","20","21","22","23","24","25","26","27","28","29","30" }),
            new SettingDef("first_person", "First-Person View", "Enable first-person mode (or F7 in-game).", "Graphics", SWITCH),
            new SettingDef("hud_scale", "HUD Scale", "Radar and HUD scale.", "Graphics", new[] { "default", "50%", "75%", "100%", "125%", "150%" }),
            new SettingDef("hud_placement", "HUD Placement", "Radar placement on ultrawide screens.", "Graphics", new[] { "default", "centered", "screen edges" }),
            new SettingDef("language", "In-Game Menu Language", "Language for F10 menu and overlay.", "Graphics", new[] { "default", "en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW", "es", "pt-BR", "ru", "it" })
        };

        // Full Advanced engine settings (searchable & filterable)
        public static readonly SettingDef[] AdvancedGraphicsDefs = new SettingDef[]
        {
            new SettingDef("directional_screen_space_shadow_quality", "Sun Screen-Space Shadows", "Fine contact shadows for sunlight.", "Shadows", Z3),
            new SettingDef("world_height_shadow_quality", "Height-Map Shadows", "Distant terrain shadow quality.", "Shadows", Z3),
            new SettingDef("bvh_quality", "Ray-Tracing BVH Quality", "Ray-tracing acceleration structure detail.", "Shadows", QUALITY),
            new SettingDef("rt_directional_shadows", "Ray-Traced Sun Shadows", "Ray-traced sunlight shadow quality.", "Shadows", QUALITY),
            new SettingDef("rt_local_shadows", "Ray-Traced Local Shadows", "Ray-traced local light shadows.", "Shadows", QUALITY),
            new SettingDef("rt_lod_light_shadows", "Ray-Traced Distant Lights", "Shadows for distant LOD lights.", "Shadows", SWITCH),
            new SettingDef("rt_dynamic_shadows", "Ray-Traced Moving Shadows", "Shadows for moving objects.", "Shadows", SWITCH),
            new SettingDef("shadow_alpha_shadow_quality", "Foliage Shadow Quality", "Shadows through leaves and fences.", "Shadows", QUALITY),
            new SettingDef("shadow_alpha_tinted_shadows", "Tinted Transparent Shadows", "Color-tinted shadows through glass.", "Shadows", SWITCH),
            new SettingDef("shadow_grass_shadows", "Grass Shadows", "Shadows cast by grass.", "Shadows", QUALITY),
            new SettingDef("shadow_long_shadows", "Long Shadows", "Extended sunset/sunrise shadows.", "Shadows", SWITCH),
            new SettingDef("shadow_particle_shadows", "Particle Shadows", "Shadows cast by particles.", "Shadows", SWITCH),

            new SettingDef("lighting_quality", "Lighting Quality", "Overall scene lighting detail.", "Lighting", QUALITY),
            new SettingDef("mirror_quality", "Mirror Quality", "Mirror reflection resolution.", "Lighting", QUALITY),
            new SettingDef("ssro_sample_count", "Screen-Space Samples", "SSRO reflection/occlusion samples.", "Lighting", new[] { "default", "1", "2", "4", "8" }),
            new SettingDef("volumetrics_lighting_quality", "Volumetric Lighting", "Lighting inside fog volumes.", "Lighting", QUALITY),
            new SettingDef("volumetrics_raymarch_resolution_unclamped", "Volumetric Full Resolution", "Unclamped volumetric raymarching.", "Lighting", SWITCH),
            new SettingDef("subsurface_scatter_quality", "Subsurface Scattering", "Skin and foliage light scatter.", "Lighting", QUALITY),
            new SettingDef("alpha_transmission", "Thin Surface Translucency", "Light passing through leaves and cloth.", "Lighting", QUALITY),
            new SettingDef("lens_flares_screen_res_div_exponent", "Lens Flare Resolution Shift", "Higher values use lighter lens flares.", "Lighting", new[] { "default", "0", "1", "2", "3", "4" }),
            new SettingDef("timecycle_quality", "Time-of-Day Quality", "Atmospheric timecycle fidelity.", "Lighting", QUALITY),
            new SettingDef("water_lighting_quality", "Water Lighting", "Lighting and caustics on water.", "Lighting", QUALITY),
            new SettingDef("water_reflection_ssr", "Water SSR", "Screen-space reflections on water.", "Lighting", SWITCH),
            new SettingDef("water_reflection_res_x", "Water Reflection Width", "Planar water reflection width.", "Lighting", new[] { "default", "256", "512", "1024", "2048" }),
            new SettingDef("water_reflection_res_y", "Water Reflection Height", "Planar water reflection height.", "Lighting", new[] { "default", "128", "256", "512", "1024" }),
            new SettingDef("water_simulation_quality", "Water Simulation", "Fluid physics simulation quality.", "Lighting", QUALITY),
            new SettingDef("water_surface_wave_sim_quality", "Water Wave Simulation", "Wave surface simulation detail.", "Lighting", QUALITY),
            new SettingDef("water_tessellation_quality", "Water Tessellation", "Geometric water subdivision.", "Lighting", QUALITY),

            new SettingDef("tree_quality", "Tree Quality", "Tree geometry and shading detail.", "World", QUALITY),
            new SettingDef("tree_tessellation_enabled", "Tree Tessellation", "Hardware tessellation on trees.", "World", SWITCH),
            new SettingDef("imposter_quality", "Imposter Quality", "Distant tree/object stand-ins.", "World", QUALITY),
            new SettingDef("small_cull_threshold", "Small Object Cull Size", "Skip drawing tiny distant objects.", "World", new[] { "default", "0", "0.5", "1", "2", "4" }),
            new SettingDef("tessellation", "Terrain Tessellation", "Global surface tessellation.", "World", QUALITY),
            new SettingDef("deepsurface_quality", "Deep Surface Quality", "Deformable mud, sand, and snow.", "World", QUALITY),
            new SettingDef("decal_quality", "Decal Quality", "Tire marks and bullet impacts.", "World", QUALITY),
            new SettingDef("pom_quality", "Parallax Occlusion", "Surface depth illusion quality.", "World", QUALITY),
            new SettingDef("damage_models_enabled", "Damage Models", "Dynamic vehicle/object deformation.", "World", SWITCH),
            new SettingDef("hair_simulation_quality", "Hair Simulation", "Strand physics quality.", "World", QUALITY),
            new SettingDef("hair_gpu_memory_budget", "Hair Memory Budget", "VRAM tier for hair strands.", "World", QUALITY),
            new SettingDef("fur_display_quality", "Fur Quality", "Fur rendering quality.", "World", QUALITY),
            new SettingDef("vehicle_lod_bias", "Vehicle Detail Bias", "LOD distance bias for vehicles.", "World", new[] { "default", "-1", "-0.5", "0", "0.5", "1" }),
            new SettingDef("vehicle_hd_count", "High-Detail Vehicles", "Max simultaneous HD vehicles.", "World", new[] { "default", "0", "1", "2", "3", "4", "6", "8" }),

            new SettingDef("texture_streaming_quality", "Texture Streaming", "Texture streamer priority.", "Textures", QUALITY),
            new SettingDef("texture_upgrades_a_frame", "Texture Upgrades / Frame", "Max mip upgrades per frame.", "Textures", new[] { "default", "1", "2", "5", "10", "20", "40" }),
            new SettingDef("texture_level_bias", "Texture Mip Bias", "Negative = sharper, positive = softer.", "Textures", new[] { "default", "-2", "-1", "-0.5", "0", "0.5", "1" }),
            new SettingDef("decoration_texture_shift", "Decoration Texture Shift", "Downshift for minor props.", "Textures", Z3),
            new SettingDef("people_texture_limit", "Character Texture Limit", "Max texture quality for NPCs.", "Textures", QUALITY),
            new SettingDef("people_props_texture_limit", "Character Props Limit", "Max texture quality for NPC props.", "Textures", QUALITY),
            new SettingDef("vehicle_texture_limit", "Vehicle Texture Limit", "Max texture quality for vehicles.", "Textures", QUALITY),
            new SettingDef("weapon_texture_limit", "Weapon Texture Limit", "Max texture quality for weapons.", "Textures", QUALITY),
            new SettingDef("texture_distance_all", "Texture Distance: All", "Global texture distance scale.", "Textures", DIST),
            new SettingDef("texture_distance_high_mat", "Texture Distance: High Mat.", "High-detail materials distance.", "Textures", new[] { "default", "0.0625", "0.125", "0.1875", "0.25", "0.375", "0.5", "1" }),
            new SettingDef("texture_distance_medium_mat", "Texture Distance: Med Mat.", "Medium-detail materials distance.", "Textures", new[] { "default", "0.125", "0.25", "0.375", "0.5", "0.75", "1", "2" }),
            new SettingDef("texture_distance_low_mat", "Texture Distance: Low Mat.", "Low-detail materials distance.", "Textures", DIST),
            new SettingDef("texture_distance_buildings", "Texture Distance: Buildings", "Building facade distance.", "Textures", DIST),
            new SettingDef("texture_distance_objects", "Texture Distance: Objects", "World object distance.", "Textures", DIST),
            new SettingDef("texture_distance_hd_models", "Texture Distance: HD Models", "Hero HD model distance.", "Textures", DIST),
            new SettingDef("texture_distance_lone_hd", "Texture Distance: Lone HD", "Standalone HD model distance.", "Textures", DIST),
            new SettingDef("texture_distance_distant", "Texture Distance: Distant", "Distant LOD distance.", "Textures", new[] { "default", "0.5", "1", "1.5", "2", "3", "4", "8" }),
            new SettingDef("texture_distance_far_1", "Texture Distance: Far 1", "Super-LOD tier 1 distance.", "Textures", new[] { "default", "1", "2", "3", "4", "6", "8", "16" }),
            new SettingDef("texture_distance_far_2", "Texture Distance: Far 2", "Super-LOD tier 2 distance.", "Textures", new[] { "default", "2", "4", "6", "8", "12", "16", "32" }),
            new SettingDef("texture_distance_far_3", "Texture Distance: Far 3", "Super-LOD tier 3 distance.", "Textures", new[] { "default", "4", "8", "12", "16", "24", "32", "64" }),
            new SettingDef("texture_distance_far_4", "Texture Distance: Far 4", "Super-LOD tier 4 distance.", "Textures", new[] { "default", "8", "16", "24", "32", "48", "64", "128" }),

            new SettingDef("taa", "Title TAA", "Leave default when using DLSS/FSR.", "Textures", new[] { "default", "0", "1", "2" }),
            new SettingDef("scaling_mode", "Title Render Scale", "Used only when upscaler is Off.", "Textures", new[] { "default", "1/1", "1/2", "2/3", "3/4", "4/5", "5/6", "7/8", "9/10", "11/12", "14/15", "29/30" }),
            new SettingDef("motion_blur_limit", "Motion Blur Limit", "Max motion blur length.", "Textures", new[] { "default", "4", "8", "12", "16", "24", "32" }),
            new SettingDef("motion_blur_scale", "Motion Blur Scale", "Motion blur intensity.", "Textures", new[] { "default", "0.25", "0.5", "0.75", "1", "1.5", "2" }),
            new SettingDef("nvapi_cvv", "NVAPI CPU-Visible VRAM", "For ReBAR NVIDIA GPUs on older Windows.", "Textures", SWITCH),
            new SettingDef("sync_interval", "VSync Interval", "Applies only when FPS cap is 0.", "Textures", new[] { "default", "1", "2", "3", "4" }),
            new SettingDef("async_compute_enabled", "Async Compute", "Title async compute queue.", "Textures", SWITCH),
            new SettingDef("transfer_queues_enabled", "Transfer Queues", "Title dedicated copy queues.", "Textures", SWITCH),
            new SettingDef("vrs_enabled", "Variable-Rate Shading", "Title VRS flag.", "Textures", SWITCH),
            new SettingDef("map_msaa", "Map MSAA", "Pause map anti-aliasing.", "Textures", SWITCH)
        };
    }

    // ========================================================================
    // Clean Launcher Config (launcher-config.ini)
    // ========================================================================
    class LauncherConfig
    {
        public string Theme = "dark";
        public string Console = "series-s";
        public string FpsCap = "30";
        public string Resolution = "Auto";
        public string DisplayMode = "borderless";
        public string Upscaler = "dlss";
        public string UpscalerScale = "0.50";
        public string DlssPreset = "M";
        public string FrameGen = "off";
        public string FrameGenerator = "Auto";
        public string Reflex = "Auto";
        public string Sharpening = "off";
        public string Prompts = "auto";
        public string ForceAf = "16";
        public string StreamBudget = "Auto";
        public string AfterLaunch = "minimize";

        public bool SkipIntro = true;
        public bool Optimize6GbVram = false;
        public bool Force60Hz = false;
        public bool NoTearing = false;
        public bool HdrOutput = false;
        public bool StrictTiledAlias = false;
        public bool RayTracing = true;
        public bool Monitor1080p = false;
        public bool FgBoost = false;
        public bool EvenPace = true;
        public bool CrashRecorder = false;
        public bool PerfRecorder = false;
        public bool LightRt = false;
        public bool SubmitAhead = false;
        public bool DualSense = false;
        public bool Trainer = false;

        public static LauncherConfig CreateAutoDefault(NativeApi.GpuInfo gpu, Size nativeRes)
        {
            LauncherConfig c = new LauncherConfig();
            c.Resolution = string.Format("{0}x{1}", nativeRes.Width, nativeRes.Height);
            if (gpu.IsNvidia)
            {
                c.Upscaler = "dlss";
                c.DlssPreset = gpu.IsNvidiaAdaOrNewer ? "M" : "E";
                c.Reflex = "Auto";
                c.FrameGenerator = "Auto";
            }
            else
            {
                c.Upscaler = "fsr"; c.DlssPreset = "Default"; c.Reflex = "off"; c.FrameGenerator = "fsr";
            }
            c.FpsCap = gpu.IsLowVram ? "30" : "60";
            // Above 1440p even the biggest cards need the lighter render size to hold a high rate.
            bool bigScreen = (long)nativeRes.Width * nativeRes.Height > 4000000L;
            c.UpscalerScale = gpu.IsLowVram || bigScreen ? "0.50" : "0.667";
            c.Optimize6GbVram = gpu.IsLowVram;
            // Only where the card has hardware frame generation and memory to spare for it.
            if (gpu.IsHighVram && gpu.IsNvidiaAdaOrNewer) c.FrameGen = "2x";
            return c;
        }

        public static LauncherConfig Load(string path, NativeApi.GpuInfo gpu, Size nativeRes)
        {
            LauncherConfig c = CreateAutoDefault(gpu, nativeRes);
            if (!File.Exists(path)) return c;
            try
            {
                foreach (string raw in File.ReadAllLines(path, Encoding.UTF8))
                {
                    string line = raw.Trim();
                    if (line.Length == 0 || line.StartsWith(";") || line.StartsWith("#") || line.StartsWith("[")) continue;
                    int idx = line.IndexOf('=');
                    if (idx <= 0) continue;
                    string k = line.Substring(0, idx).Trim().ToLowerInvariant();
                    string v = line.Substring(idx + 1).Trim();
                    bool b = v == "1" || v.Equals("true", StringComparison.OrdinalIgnoreCase);
                    switch (k)
                    {
                        case "theme": c.Theme = v; break;
                        case "console": c.Console = v; break;
                        case "fps_cap":
                        case "target_fps":
                            if (v == "30" || v == "40" || v == "45" || v == "60") c.FpsCap = v;
                            else if (v.Equals("uncap", StringComparison.OrdinalIgnoreCase) || v == "0" || v == "240" || v == "1000") c.FpsCap = "Uncap";
                            break;
                        case "resolution": c.Resolution = v; break;
                        case "display_mode": c.DisplayMode = v; break;
                        case "upscaler": c.Upscaler = v; break;
                        case "upscaler_scale": c.UpscalerScale = v; break;
                        case "dlss_preset": c.DlssPreset = v; break;
                        case "frame_gen": c.FrameGen = v == "6x" ? "5x" : v; break;
                        case "frame_generator": c.FrameGenerator = v; break;
                        case "reflex": c.Reflex = v.Equals("auto", StringComparison.OrdinalIgnoreCase) ? "Auto" : v.ToLowerInvariant(); break;
                        case "sharpening": c.Sharpening = (v == "0" ? "off" : (v == "1" ? "0.5" : v)); break;
                        case "prompts": c.Prompts = v; break;
                        case "force_af": c.ForceAf = v; break;
                        case "stream_budget": c.StreamBudget = v; break;
                        case "after_launch": c.AfterLaunch = v; break;
                        case "skip_intro": c.SkipIntro = b; break;
                        case "optimize_6gb_vram": c.Optimize6GbVram = b; break;
                        case "force_60hz": c.Force60Hz = b; break;
                        case "no_tearing": c.NoTearing = b; break;
                        case "hdr_output": c.HdrOutput = b; break;
                        case "strict_tiled_alias": c.StrictTiledAlias = b; break;
                        case "ray_tracing": c.RayTracing = b; break;
                        case "monitor_1080p": c.Monitor1080p = b; break;
                        case "fg_boost": c.FgBoost = b; break;
                        case "even_pace": c.EvenPace = b; break;
                        case "crash_recorder": c.CrashRecorder = b; break;
                        case "perf_recorder": c.PerfRecorder = b; break;
                        case "light_rt": c.LightRt = b; break;
                        case "submit_ahead": c.SubmitAhead = b; break;
                        case "dualsense": c.DualSense = b; break;
                        case "trainer": c.Trainer = b; break;
                    }
                }
            }
            catch { }
            return c;
        }

        public void Save(string path)
        {
            StringBuilder sb = new StringBuilder();
            sb.AppendLine("; Nate Zee Launcher Config");
            sb.AppendLine("[launcher]");
            sb.AppendLine("theme = " + Theme);
            sb.AppendLine("console = " + Console);
            sb.AppendLine("fps_cap = " + FpsCap);
            sb.AppendLine("resolution = " + Resolution);
            sb.AppendLine("display_mode = " + DisplayMode);
            sb.AppendLine("upscaler = " + Upscaler);
            sb.AppendLine("upscaler_scale = " + UpscalerScale);
            sb.AppendLine("dlss_preset = " + DlssPreset);
            sb.AppendLine("frame_gen = " + FrameGen);
            sb.AppendLine("frame_generator = " + FrameGenerator);
            sb.AppendLine("reflex = " + Reflex);
            sb.AppendLine("sharpening = " + Sharpening);
            sb.AppendLine("prompts = " + Prompts);
            sb.AppendLine("force_af = " + ForceAf);
            sb.AppendLine("stream_budget = " + StreamBudget);
            sb.AppendLine("after_launch = " + AfterLaunch);
            sb.AppendLine("skip_intro = " + (SkipIntro ? "1" : "0"));
            sb.AppendLine("optimize_6gb_vram = " + (Optimize6GbVram ? "1" : "0"));
            sb.AppendLine("force_60hz = " + (Force60Hz ? "1" : "0"));
            sb.AppendLine("no_tearing = " + (NoTearing ? "1" : "0"));
            sb.AppendLine("hdr_output = " + (HdrOutput ? "1" : "0"));
            sb.AppendLine("ray_tracing = " + (RayTracing ? "1" : "0"));
            sb.AppendLine("monitor_1080p = " + (Monitor1080p ? "1" : "0"));
            sb.AppendLine("fg_boost = " + (FgBoost ? "1" : "0"));
            sb.AppendLine("even_pace = " + (EvenPace ? "1" : "0"));
            sb.AppendLine("crash_recorder = " + (CrashRecorder ? "1" : "0"));
            sb.AppendLine("perf_recorder = " + (PerfRecorder ? "1" : "0"));
            sb.AppendLine("light_rt = " + (LightRt ? "1" : "0"));
            sb.AppendLine("submit_ahead = " + (SubmitAhead ? "1" : "0"));
            sb.AppendLine("strict_tiled_alias = " + (StrictTiledAlias ? "1" : "0"));
            sb.AppendLine("dualsense = " + (DualSense ? "1" : "0"));
            sb.AppendLine("trainer = " + (Trainer ? "1" : "0"));
            File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        }
    }

    // ========================================================================
    // Auto-Save settings.ini Helper
    // ========================================================================
    static class GameSettingsIni
    {
        public static string GetPath(string natezeeRoot) { return Path.Combine(natezeeRoot, @"data\7952987A\settings.ini"); }

        public static Dictionary<string, string> Load(string iniPath)
        {
            Dictionary<string, string> map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (!File.Exists(iniPath)) return map;
            try
            {
                foreach (string raw in File.ReadAllLines(iniPath, Encoding.UTF8))
                {
                    string t = raw.Trim();
                    if (t.Length == 0 || t.StartsWith(";") || t.StartsWith("#") || t.StartsWith("[")) continue;
                    int eq = t.IndexOf('=');
                    if (eq <= 0) continue;
                    string k = t.Substring(0, eq).Trim();
                    string v = t.Substring(eq + 1);
                    int cmt = v.IndexOfAny(new[] { ';', '#' });
                    if (cmt >= 0) v = v.Substring(0, cmt);
                    v = v.Trim();
                    string renamed;
                    if (SettingsCatalog.RenamedKeys.TryGetValue(k, out renamed)) k = renamed;
                    if (k.Length > 0 && v.Length > 0) map[k] = v;
                }
            }
            catch { }
            return map;
        }

        public static void SetSingleKey(string iniPath, string key, string value)
        {
            var dict = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { { key, value } };
            Save(iniPath, dict);
        }

        public static void Save(string iniPath, Dictionary<string, string> updates)
        {
            string dir = Path.GetDirectoryName(iniPath);
            if (!Directory.Exists(dir)) Directory.CreateDirectory(dir);
            string bakPath = iniPath + ".launcher.bak";
            if (File.Exists(iniPath) && !File.Exists(bakPath))
                File.Copy(iniPath, bakPath, false);

            HashSet<string> picSet = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
            {
                "language", "resolution", "frame_rate", "upscaler", "upscaler_mode", "upscaler_sharpening",
                "hud_placement", "hud_scale", "crowd_density", "traffic_density", "depth_of_field", "heat_haze", "exposure", "frame_generation", "frame_generator", "reflex",
                "texture_detail", "nvapi_cvv", "first_person", "scaling_mode", "taa", "motion_blur",
                "motion_blur_limit", "motion_blur_scale", "gamma", "sync_interval"
            };

            Dictionary<string, string> merged = Load(iniPath);
            foreach (var kv in updates)
            {
                if (string.IsNullOrEmpty(kv.Value) || kv.Value.Equals("default", StringComparison.OrdinalIgnoreCase))
                    merged.Remove(kv.Key);
                else
                    merged[kv.Key] = kv.Value;
            }

            StringBuilder sb = new StringBuilder();
            sb.AppendLine("; Managed by Nate Zee Launcher");
            sb.AppendLine("[picture]");
            foreach (var kv in merged.Where(p => picSet.Contains(p.Key))) sb.AppendLine(kv.Key + " = " + kv.Value);
            sb.AppendLine();
            sb.AppendLine("[untested]");
            foreach (var kv in merged.Where(p => !picSet.Contains(p.Key))) sb.AppendLine(kv.Key + " = " + kv.Value);
            File.WriteAllText(iniPath, sb.ToString(), new UTF8Encoding(false));
        }
    }

    // ========================================================================
    // Custom Vector Graphics & Premium Controls
    // ========================================================================
    static class Gfx
    {
        public static GraphicsPath RoundPath(RectangleF r, float rad)
        {
            GraphicsPath p = new GraphicsPath();
            float d = Math.Max(1f, Math.Min(rad * 2f, Math.Min(r.Width, r.Height)));
            p.AddArc(r.X, r.Y, d, d, 180, 90);
            p.AddArc(r.Right - d, r.Y, d, d, 270, 90);
            p.AddArc(r.Right - d, r.Bottom - d, d, d, 0, 90);
            p.AddArc(r.X, r.Bottom - d, d, d, 90, 90);
            p.CloseFigure();
            return p;
        }

        public static void FillRound(Graphics g, Brush b, RectangleF r, float rad)
        {
            using (GraphicsPath p = RoundPath(r, rad)) g.FillPath(b, p);
        }

        public static void DrawRound(Graphics g, Pen pen, RectangleF r, float rad)
        {
            using (GraphicsPath p = RoundPath(r, rad)) g.DrawPath(pen, p);
        }

        // The N mark (nate-zee-logo.svg): corners in units of its width, 4 points = rounded, 1 = sharp
        private static readonly float[] MarkXY = { 0.0000f, 0.0300f, 0.0000f, 0.0134f, 0.0134f, 0.0000f, 0.0300f, 0.0000f, 0.2700f, 0.0000f, 0.2866f, 0.0000f, 0.3090f, 0.0100f, 0.3201f, 0.0223f, 0.6600f, 0.4000f, 0.6600f, 0.0300f, 0.6600f, 0.0134f, 0.6734f, 0.0000f, 0.6900f, 0.0000f, 0.9700f, 0.0000f, 0.9866f, 0.0000f, 1.0000f, 0.0134f, 1.0000f, 0.0300f, 1.0000f, 0.8500f, 1.0000f, 0.8666f, 0.9866f, 0.8800f, 0.9700f, 0.8800f, 0.7300f, 0.8800f, 0.7134f, 0.8800f, 0.6910f, 0.8700f, 0.6799f, 0.8577f, 0.3400f, 0.4800f, 0.3400f, 0.8500f, 0.3400f, 0.8666f, 0.3266f, 0.8800f, 0.3100f, 0.8800f, 0.0300f, 0.8800f, 0.0134f, 0.8800f, 0.0000f, 0.8666f, 0.0000f, 0.8500f };
        private static readonly int[] MarkCorners = { 4, 4, 1, 4, 4, 4, 4, 1, 4, 4 };

        public static void DrawEmblem(Graphics g, RectangleF bounds)
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.PixelOffsetMode = PixelOffsetMode.HighQuality;
            float w = bounds.Width, h = w * 0.88f, x = bounds.X, y = bounds.Y + (bounds.Height - h) / 2f;
            using (GraphicsPath mark = new GraphicsPath())
            {
                PointF last = PointF.Empty; int at = 0;
                foreach (int n in MarkCorners)
                {
                    PointF[] c = new PointF[n];
                    for (int k = 0; k < n; k++, at += 2) c[k] = new PointF(x + MarkXY[at] * w, y + MarkXY[at + 1] * w);
                    if (!last.IsEmpty) mark.AddLine(last, c[0]);
                    if (n == 4) mark.AddBezier(c[0], c[1], c[2], c[3]);
                    last = c[n - 1];
                }
                mark.CloseFigure();
                using (LinearGradientBrush fill = new LinearGradientBrush(new PointF(x - 1, y - 1), new PointF(x + w + 1, y + h + 1), Color.Black, Color.White))
                {
                    fill.InterpolationColors = new ColorBlend(3) { Positions = new[] { 0f, 0.5f, 1f }, Colors = new[] { Color.FromArgb(43, 123, 255), Color.FromArgb(154, 92, 255), Color.FromArgb(255, 79, 168) } };
                    g.FillPath(fill, mark);
                }
            }
        }
    }

    class ThemedMenuRenderer : ToolStripProfessionalRenderer
    {
        private readonly Palette _pal;
        public ThemedMenuRenderer(Palette pal) { _pal = pal; }
        protected override void OnRenderToolStripBackground(ToolStripRenderEventArgs e)
        {
            using (SolidBrush b = new SolidBrush(_pal.BgElevated)) e.Graphics.FillRectangle(b, e.AffectedBounds);
        }
        protected override void OnRenderToolStripBorder(ToolStripRenderEventArgs e)
        {
            using (Pen p = new Pen(_pal.BorderStrong, 1f)) e.Graphics.DrawRectangle(p, 0, 0, e.AffectedBounds.Width - 1, e.AffectedBounds.Height - 1);
        }
        protected override void OnRenderMenuItemBackground(ToolStripItemRenderEventArgs e)
        {
            Rectangle r = new Rectangle(3, 1, e.Item.Width - 6, e.Item.Height - 2);
            if (e.Item.Selected) { using (SolidBrush b = new SolidBrush(_pal.Accent)) Gfx.FillRound(e.Graphics, b, r, 4); }
            else { using (SolidBrush b = new SolidBrush(_pal.BgElevated)) e.Graphics.FillRectangle(b, e.Item.ContentRectangle); }
        }
        protected override void OnRenderItemText(ToolStripItemTextRenderEventArgs e)
        {
            e.TextColor = e.Item.Selected ? _pal.AccentFg : _pal.Fg;
            base.OnRenderItemText(e);
        }
    }

    class NavButton : Control
    {
        public bool Active { get; set; }
        public string Glyph { get; set; }
        public int BadgeCount { get; set; }
        public Palette Pal { get; set; }
        public float Dpi { get; set; }
        private bool _hover;

        public NavButton(string glyph, string text, float dpi, int widthPx = 104)
        {
            Glyph = glyph; Text = text; Dpi = dpi;
            Size = new Size((int)Math.Round(widthPx * dpi), (int)Math.Round(38 * dpi));
            Cursor = Cursors.Hand;
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        }
        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnPaint(PaintEventArgs e)
        {
            if (Pal == null) return;
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Pal.BgElevated);

            RectangleF pill = new RectangleF(1f, 1f, Width - 2f, Height - 2f);
            if (Active)
            {
                using (SolidBrush b = new SolidBrush(Pal.Surface)) Gfx.FillRound(g, b, pill, 6 * Dpi);
                using (SolidBrush acc = new SolidBrush(Pal.Accent))
                    Gfx.FillRound(g, acc, new RectangleF(10 * Dpi, Height - 3.5f * Dpi, Width - 20 * Dpi, Math.Max(2.2f, 2.5f * Dpi)), 1.2f * Dpi);
            }
            else if (_hover)
            {
                using (SolidBrush b = new SolidBrush(Pal.SurfaceHover)) Gfx.FillRound(g, b, pill, 6 * Dpi);
            }

            Color tc = Active ? Pal.Fg : (_hover ? Pal.Fg : Pal.FgMuted);
            Color gc = Active ? Pal.Accent : (_hover ? Pal.Fg : Pal.FgSubtle);
            DrawVectorIcon(g, gc);

            float leftX = 33f * Dpi;
            float rightPad = BadgeCount > 0 ? (28f * Dpi) : (8f * Dpi);
            StringFormat sf = new StringFormat { Alignment = StringAlignment.Near, LineAlignment = StringAlignment.Center, Trimming = StringTrimming.EllipsisCharacter, FormatFlags = StringFormatFlags.NoWrap };
            using (Font tf = new Font("Segoe UI", 9.1f, Active ? FontStyle.Bold : FontStyle.Regular))
            using (SolidBrush tb = new SolidBrush(tc))
                g.DrawString(Text, tf, tb, new RectangleF(leftX, 0, Math.Max(20f, Width - leftX - rightPad), Height), sf);

            if (BadgeCount > 0)
            {
                string bTxt = BadgeCount > 9 ? "9+" : BadgeCount.ToString(CultureInfo.InvariantCulture);
                float bw = 17f * Dpi, bh = 16f * Dpi;
                RectangleF br = new RectangleF(Width - bw - 7f * Dpi, (Height - bh) * 0.5f, bw, bh);
                using (SolidBrush bb = new SolidBrush(Pal.Warn)) Gfx.FillRound(g, bb, br, bh * 0.5f);
                using (Font bf = new Font("Segoe UI", 7.3f, FontStyle.Bold))
                using (SolidBrush btb = new SolidBrush(Color.FromArgb(12, 16, 24)))
                    g.DrawString(bTxt, bf, btb, br, new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center });
            }
        }

        private void DrawVectorIcon(Graphics g, Color c)
        {
            float cx = 19f * Dpi, cy = Height * 0.5f, s = 5.0f * Dpi;
            using (Pen p = new Pen(c, Math.Max(1.4f, 1.45f * Dpi)) { StartCap = LineCap.Round, EndCap = LineCap.Round, LineJoin = LineJoin.Round })
            using (SolidBrush b = new SolidBrush(c))
            {
                if (Glyph == "play")
                {
                    PointF[] tri = new[] { new PointF(cx - s * 0.6f, cy - s * 0.85f), new PointF(cx + s * 0.9f, cy), new PointF(cx - s * 0.6f, cy + s * 0.85f) };
                    g.FillPolygon(b, tri);
                }
                else if (Glyph == "setup")
                {
                    PointF[] sh = new[] {
                        new PointF(cx, cy - s * 1.05f),
                        new PointF(cx + s * 0.88f, cy - s * 0.65f),
                        new PointF(cx + s * 0.76f, cy + s * 0.3f),
                        new PointF(cx, cy + s * 1.05f),
                        new PointF(cx - s * 0.76f, cy + s * 0.3f),
                        new PointF(cx - s * 0.88f, cy - s * 0.65f)
                    };
                    g.DrawPolygon(p, sh);
                    g.DrawLines(p, new[] { new PointF(cx - s * 0.36f, cy + s * 0.02f), new PointF(cx - s * 0.08f, cy + s * 0.34f), new PointF(cx + s * 0.42f, cy - s * 0.30f) });
                }
                else if (Glyph == "settings")
                {
                    g.DrawLine(p, cx - s, cy - s * 0.42f, cx + s, cy - s * 0.42f);
                    g.DrawLine(p, cx - s, cy + s * 0.42f, cx + s, cy + s * 0.42f);
                    float r = 2.0f * Dpi;
                    g.FillEllipse(b, cx - s * 0.45f - r, cy - s * 0.42f - r, r * 2, r * 2);
                    g.FillEllipse(b, cx + s * 0.38f - r, cy + s * 0.42f - r, r * 2, r * 2);
                }
                else
                {
                    g.DrawRectangle(p, cx - s, cy - s * 0.78f, s * 2f, s * 1.56f);
                    g.DrawLines(p, new[] { new PointF(cx - s * 0.52f, cy - s * 0.28f), new PointF(cx - s * 0.14f, cy), new PointF(cx - s * 0.52f, cy + s * 0.28f) });
                    g.DrawLine(p, cx + s * 0.05f, cy + s * 0.28f, cx + s * 0.52f, cy + s * 0.28f);
                }
            }
        }
    }

    class AccentButton : Control
    {
        public bool Primary { get; set; }
        public bool DangerStyle { get; set; }
        public Palette Pal { get; set; }
        private bool _hover, _down;

        public AccentButton(string text, bool primary = false)
        {
            Text = text; Primary = primary; Cursor = Cursors.Hand;
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        }
        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; _down = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnMouseDown(MouseEventArgs e) { _down = true; Invalidate(); base.OnMouseDown(e); }
        protected override void OnMouseUp(MouseEventArgs e) { _down = false; Invalidate(); base.OnMouseUp(e); }
        protected override void OnPaint(PaintEventArgs e)
        {
            if (Pal == null) return;
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Parent != null ? Parent.BackColor : Pal.Bg);

            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1.5f, Height - 1.5f);
            Color fill, fg, border;
            if (!Enabled) { fill = Pal.Surface; fg = Pal.FgSubtle; border = Pal.Border; }
            else if (Primary)
            {
                fill = _down ? Pal.AccentDark : (_hover ? Pal.AccentHover : Pal.Accent);
                fg = Pal.AccentFg;
                border = _hover ? Pal.AccentLight : Pal.Accent;
            }
            else if (DangerStyle) { fill = _hover ? Color.FromArgb(185, 28, 28) : Color.FromArgb(148, 24, 24); fg = Color.White; border = fill; }
            else { fill = _hover ? Pal.SurfaceHover : Pal.Surface; fg = Pal.Fg; border = _hover ? Pal.BorderStrong : Pal.Border; }

            using (SolidBrush b = new SolidBrush(fill)) Gfx.FillRound(g, b, r, 6);
            using (Pen pen = new Pen(border, 1f)) Gfx.DrawRound(g, pen, r, 6);
            using (Font f = new Font("Segoe UI", Primary ? 9.6f : 8.8f, Primary ? FontStyle.Bold : FontStyle.Regular))
            using (SolidBrush tb = new SolidBrush(fg))
                g.DrawString(Text, f, tb, r, new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center });
        }
    }

    class ToggleSwitch : Control
    {
        private bool _checked, _hover;
        public Palette Pal { get; set; }
        public event EventHandler CheckedChanged;

        public bool Checked
        {
            get { return _checked; }
            set { if (_checked != value) { _checked = value; Invalidate(); if (CheckedChanged != null) CheckedChanged(this, EventArgs.Empty); } }
        }
        public ToggleSwitch(float dpi)
        {
            Size = new Size((int)Math.Round(46 * dpi), (int)Math.Round(24 * dpi));
            Cursor = Cursors.Hand;
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        }
        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnClick(EventArgs e) { Checked = !Checked; base.OnClick(e); }
        protected override void OnPaint(PaintEventArgs e)
        {
            if (Pal == null) return;
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Parent != null ? Parent.BackColor : Pal.BgElevated);
            RectangleF track = new RectangleF(1, 1, Width - 3, Height - 3);
            float rad = track.Height / 2f;
            Color bg = _checked ? (_hover ? Pal.AccentHover : Pal.Accent) : (_hover ? Pal.SurfaceHover : Pal.Surface);
            Color bd = _checked ? bg : (_hover ? Pal.BorderStrong : Pal.Border);
            using (SolidBrush b = new SolidBrush(bg)) Gfx.FillRound(g, b, track, rad);
            using (Pen p = new Pen(bd, 1f)) Gfx.DrawRound(g, p, track, rad);
            float pad = 3.5f, thumbD = track.Height - pad * 2f;
            float tx = _checked ? (track.Right - thumbD - pad) : (track.Left + pad);
            using (SolidBrush tb = new SolidBrush(_checked ? Pal.AccentFg : Pal.FgMuted))
                g.FillEllipse(tb, tx, track.Top + pad, thumbD, thumbD);
        }
    }

    class SegmentedControl : Control
    {
        public string[] Items { get; private set; }
        public Palette Pal { get; set; }
        private int _selected = 0, _hoverIdx = -1;
        public event EventHandler SelectedChanged;

        public string SelectedValue
        {
            get { return (Items != null && _selected >= 0 && _selected < Items.Length) ? Items[_selected] : ""; }
            set
            {
                if (Items == null) return;
                for (int i = 0; i < Items.Length; i++)
                {
                    if (string.Equals(Items[i], value, StringComparison.OrdinalIgnoreCase))
                    {
                        if (_selected != i) { _selected = i; Invalidate(); }
                        return;
                    }
                }
            }
        }

        public SegmentedControl(string[] items, float dpi)
        {
            Items = items; Cursor = Cursors.Hand;
            Height = (int)Math.Round(30 * dpi);
            int totalW = 0;
            foreach (string it in items) totalW += Math.Max(46, it.Length * 8 + 20);
            Width = (int)Math.Round(Math.Min(355, Math.Max(136, totalW)) * dpi);
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        }
        private int HitIndex(int mx)
        {
            if (Items == null || Items.Length == 0) return -1;
            return Math.Max(0, Math.Min(Items.Length - 1, (int)((mx - 2f) / ((Width - 4f) / Items.Length))));
        }
        protected override void OnMouseMove(MouseEventArgs e) { int h = HitIndex(e.X); if (h != _hoverIdx) { _hoverIdx = h; Invalidate(); } base.OnMouseMove(e); }
        protected override void OnMouseLeave(EventArgs e) { _hoverIdx = -1; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnMouseClick(MouseEventArgs e)
        {
            int idx = HitIndex(e.X);
            if (idx >= 0 && idx != _selected) { _selected = idx; Invalidate(); if (SelectedChanged != null) SelectedChanged(this, EventArgs.Empty); }
            base.OnMouseClick(e);
        }
        protected override void OnPaint(PaintEventArgs e)
        {
            if (Pal == null || Items == null || Items.Length == 0) return;
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Parent != null ? Parent.BackColor : Pal.BgElevated);
            RectangleF outer = new RectangleF(0.5f, 0.5f, Width - 1.5f, Height - 1.5f);
            using (SolidBrush bg = new SolidBrush(Pal.Surface)) Gfx.FillRound(g, bg, outer, 6);
            using (Pen bd = new Pen(Pal.Border, 1f)) Gfx.DrawRound(g, bd, outer, 6);
            float segW = (Width - 6f) / Items.Length;
            StringFormat sf = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center, Trimming = StringTrimming.EllipsisCharacter };
            for (int i = 0; i < Items.Length; i++)
            {
                RectangleF sr = new RectangleF(3f + i * segW, 3f, segW, Height - 6f);
                bool active = (i == _selected);
                if (active) { using (SolidBrush ab = new SolidBrush(Pal.Accent)) Gfx.FillRound(g, ab, sr, 4.5f); }
                else if (i == _hoverIdx) { using (SolidBrush hb = new SolidBrush(Pal.SurfaceHover)) Gfx.FillRound(g, hb, sr, 4.5f); }
                Color fg = active ? Pal.AccentFg : (i == _hoverIdx ? Pal.Fg : Pal.FgMuted);
                using (Font f = new Font("Segoe UI", 8.2f, active ? FontStyle.Bold : FontStyle.Regular))
                using (SolidBrush tb = new SolidBrush(fg)) g.DrawString(Items[i], f, tb, sr, sf);
            }
        }
    }

    class ModernDropdown : Control
    {
        public List<string> Items { get; private set; }
        public bool AllowCustom { get; set; }
        public Palette Pal { get; set; }
        private string _value = "";
        private bool _hover;
        public event EventHandler SelectedChanged;

        public string SelectedValue
        {
            get { return _value; }
            set { if (_value != value) { _value = value ?? ""; Invalidate(); } }
        }
        public ModernDropdown(IEnumerable<string> items, float dpi, int logicalW = 175, bool allowCustom = false)
        {
            Items = new List<string>(items); AllowCustom = allowCustom;
            _value = Items.Count > 0 ? Items[0] : "";
            Size = new Size((int)Math.Round(logicalW * dpi), (int)Math.Round(30 * dpi));
            Cursor = Cursors.Hand;
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        }
        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnClick(EventArgs e)
        {
            base.OnClick(e);
            if (Pal == null) return;
            ContextMenuStrip cms = new ContextMenuStrip { Renderer = new ThemedMenuRenderer(Pal), ShowImageMargin = false, Font = new Font("Segoe UI", 8.8f), MaximumSize = new Size(Math.Max(Width, 210), 340) };
            foreach (string opt in Items)
            {
                string captured = opt;
                bool isSel = string.Equals(opt, _value, StringComparison.OrdinalIgnoreCase);
                ToolStripMenuItem mi = new ToolStripMenuItem(isSel ? ("\u25CF  " + opt) : ("    " + opt));
                mi.Click += (s, ev) => { if (_value != captured) { _value = captured; Invalidate(); if (SelectedChanged != null) SelectedChanged(this, EventArgs.Empty); } };
                cms.Items.Add(mi);
            }
            if (AllowCustom)
            {
                cms.Items.Add(new ToolStripSeparator());
                ToolStripMenuItem ci = new ToolStripMenuItem("    Custom...");
                ci.Click += (s, ev) =>
                {
                    string entered = PromptCustom(FindForm(), _value, Pal);
                    if (entered != null && entered.Trim().Length > 0) { _value = entered.Trim(); Invalidate(); if (SelectedChanged != null) SelectedChanged(this, EventArgs.Empty); }
                };
                cms.Items.Add(ci);
            }
            cms.Show(this, new Point(0, Height + 2));
        }

        private static string PromptCustom(Form owner, string current, Palette pal)
        {
            using (Form dlg = new Form { Text = "Custom Value", FormBorderStyle = FormBorderStyle.FixedDialog, StartPosition = FormStartPosition.CenterParent, MaximizeBox = false, MinimizeBox = false, ClientSize = new Size(300, 114), BackColor = pal.BgElevated, ForeColor = pal.Fg, Font = new Font("Segoe UI", 9.2f) })
            {
                dlg.HandleCreated += (s, e) => NativeApi.SetTitleBarTheme(dlg.Handle, pal.IsDark);
                TextBox tb = new TextBox { Text = current, Location = new Point(16, 16), Size = new Size(268, 28), BackColor = pal.Surface, ForeColor = pal.Fg, BorderStyle = BorderStyle.FixedSingle };
                Button ok = new Button { Text = "Apply", DialogResult = DialogResult.OK, Location = new Point(124, 62), Size = new Size(76, 32), FlatStyle = FlatStyle.Flat, BackColor = pal.Accent, ForeColor = pal.AccentFg };
                ok.FlatAppearance.BorderSize = 0;
                Button cancel = new Button { Text = "Cancel", DialogResult = DialogResult.Cancel, Location = new Point(208, 62), Size = new Size(76, 32), FlatStyle = FlatStyle.Flat, BackColor = pal.Surface, ForeColor = pal.Fg };
                cancel.FlatAppearance.BorderColor = pal.Border;
                dlg.Controls.AddRange(new Control[] { tb, ok, cancel });
                dlg.AcceptButton = ok; dlg.CancelButton = cancel;
                return dlg.ShowDialog(owner) == DialogResult.OK ? tb.Text : null;
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            if (Pal == null) return;
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Parent != null ? Parent.BackColor : Pal.BgElevated);
            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1.5f, Height - 1.5f);
            using (SolidBrush b = new SolidBrush(_hover ? Pal.SurfaceHover : Pal.Surface)) Gfx.FillRound(g, b, r, 6);
            using (Pen p = new Pen(_hover ? Pal.BorderStrong : Pal.Border, 1f)) Gfx.DrawRound(g, p, r, 6);
            using (Font f = new Font("Segoe UI", 8.8f))
            using (SolidBrush tb = new SolidBrush(Pal.Fg))
                g.DrawString(_value, f, tb, new RectangleF(10, 0, Width - 30, Height), new StringFormat { Alignment = StringAlignment.Near, LineAlignment = StringAlignment.Center, Trimming = StringTrimming.EllipsisCharacter });
            float cx = Width - 14f, cy = Height / 2f;
            using (Pen cp = new Pen(_hover ? Pal.Accent : Pal.FgMuted, 1.6f) { StartCap = LineCap.Round, EndCap = LineCap.Round })
            { g.DrawLine(cp, cx - 4f, cy - 2f, cx, cy + 2.5f); g.DrawLine(cp, cx, cy + 2.5f, cx + 4f, cy - 2f); }
        }
    }

    class CardPanel : Panel
    {
        public Palette Pal { get; set; }
        public bool TopAccentBar { get; set; }
        public CardPanel() { SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true); }
        protected override void OnPaint(PaintEventArgs e)
        {
            if (Pal == null) { base.OnPaint(e); return; }
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Parent != null ? Parent.BackColor : Pal.Bg);
            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1.5f, Height - 1.5f);
            using (GraphicsPath clip = Gfx.RoundPath(r, 8))
            {
                using (SolidBrush b = new SolidBrush(Pal.BgElevated)) g.FillPath(b, clip);
                if (TopAccentBar && Width > 10)
                {
                    g.SetClip(clip);
                    using (SolidBrush bAcc = new SolidBrush(Pal.Accent))
                        g.FillRectangle(bAcc, 0, 0, Width, 2.5f);
                    g.ResetClip();
                }
                using (Pen p = new Pen(Pal.Border, 1f)) g.DrawPath(p, clip);
            }
        }
    }

    class SettingRowPanel : Panel
    {
        public string SettingKey, Category, TitleText, DescText;
        public bool IsModified;
        public Palette Pal;
        public Control RightControl;
        public Func<string> GetValue;
        public Action<string> SetValue;
        private readonly float _dpi;

        public SettingRowPanel(string key, string category, string title, string desc, float dpi, bool compact = false)
        {
            SettingKey = key; Category = category; TitleText = title; DescText = desc; _dpi = dpi;
            Height = (int)Math.Round((compact ? 48 : 54) * dpi);
            Margin = new Padding(0);
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            Resize += (s, e) => PositionRightControl();
        }
        public void AttachControl(Control ctrl) { RightControl = ctrl; Controls.Add(ctrl); PositionRightControl(); }
        public void PositionRightControl()
        {
            if (RightControl == null) return;
            RightControl.Left = Math.Max((int)Math.Round(210 * _dpi), Width - RightControl.Width - (int)Math.Round(16 * _dpi));
            RightControl.Top = (Height - RightControl.Height) / 2;
        }
        protected override void OnPaint(PaintEventArgs e)
        {
            if (Pal == null) return;
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Pal.BgElevated);
            int padL = (int)Math.Round(16 * _dpi);
            int rightLimit = RightControl != null ? (RightControl.Left - (int)Math.Round(14 * _dpi)) : (Width - padL);
            int textW = Math.Max(100, rightLimit - padL);
            int titleX = padL;
            bool hasDesc = !string.IsNullOrEmpty(DescText);
            float titleY = hasDesc ? (7f * _dpi) : ((Height - 20f * _dpi) / 2f);
            if (IsModified)
            {
                float d = 7f * _dpi;
                using (SolidBrush dot = new SolidBrush(Pal.Accent)) g.FillEllipse(dot, padL, titleY + 5f * _dpi, d, d);
                titleX += (int)Math.Round(13 * _dpi);
                textW -= (int)Math.Round(13 * _dpi);
            }
            StringFormat sf = new StringFormat { Trimming = StringTrimming.EllipsisCharacter, FormatFlags = StringFormatFlags.NoWrap };
            using (Font tf = new Font("Segoe UI", 9.1f, FontStyle.Bold))
            using (SolidBrush tb = new SolidBrush(Pal.Fg))
                g.DrawString(TitleText, tf, tb, new RectangleF(titleX, titleY, textW, 20f * _dpi), sf);
            if (hasDesc)
            {
                using (Font df = new Font("Segoe UI", 8.0f))
                using (SolidBrush db = new SolidBrush(Pal.FgMuted))
                    g.DrawString(DescText, df, db, new RectangleF(padL, 28f * _dpi, Math.Max(100, rightLimit - padL), 18f * _dpi), sf);
            }
            using (Pen div = new Pen(Pal.Border, 1f)) g.DrawLine(div, padL, Height - 1, Width - padL, Height - 1);
        }
    }

    // ========================================================================
    // Main launcher form
    // ========================================================================
    class LauncherForm : Form
    {
        private const string AppVersion = "0.1";
        private readonly string _natezeeRoot, _configPath;
        private readonly NativeApi.GpuInfo _gpu;
        private readonly Size _nativeRes;
        private readonly int _nativeHz, _logicalCores;
        private readonly float _dpi;

        private LauncherConfig _cfg;
        private Palette _pal;
        private string _gameDir = "";
        private bool _loadingUi = false;
        private bool _advancedBuilt = false;
        private string _advFilter = "All";

        private int S(int px) { return (int)Math.Round(px * _dpi); }
        private Point P(int x, int y) { return new Point(S(x), S(y)); }
        private Size Z(int w, int h) { return new Size(S(w), S(h)); }

        private Process _activeProc;
        private string _activeKind = "";
        private bool _downloadingRuntimes = false;
        private bool _checkingUpdates = false;
        private AppUpdater.ReleaseInfo _pendingUpdate = null;
        private string _missingAction = "";
        private int? _nvShaderHeapMb = null;
        private bool _pagefilePrompted = false;
        private bool _switchedTo60 = false;
        private int _origHz = 0;
        private StreamWriter _logWriter;
        private string _activeLogPath, _activeArchivePath;
        private readonly object _logLock = new object();

        // Top Bar & Bottom Status Bar (Opsi B: Top-Nav + 2-Column Bento Deck, zero sidebar)
        private Panel _topBar, _bottomBar, _contentHost, _brandLogoPanel;
        private Label _lblBrandMain, _lblVersionCaption;
        private NavButton _navPlay, _navSetup, _navSettings, _navLogs;
        private AccentButton _btnThemeToggle, _btnCheckUpdate;

        // Pages
        private Panel _pagePlay, _pageSetup, _pageSettings, _pageLogs;

        // Play Page
        private CardPanel _cardHero;
        private TableLayoutPanel _bentoGrid;
        private Label _lblHeroStatus, _lblPreloadStat, _lblFactsBar, _lblReadinessPill, _lblFgTileDesc;
        private AccentButton _btnPlay, _btnStop, _btnPreload, _btnMissingFix;
        private ProgressBar _progPreload;

        // Quick Settings on Play (synced live with Settings)
        private ModernDropdown _qRes, _qScale;
        private SegmentedControl _qFps, _qUpscaler, _qFg, _qTex;
        private ToggleSwitch _qOpt6Gb;

        // PC Setup Page
        private Label _lblSetupSummary, _lblGpuPrefVal, _lblSavesVal, _lblCacheVal;
        private AccentButton _btnFixAllSetup;

        // Settings Sub-tabs (4 clean tabs: Display & Upscaling, Graphics, Controls, Engine INI)
        private AccentButton _subBtnGfx, _subBtnUp, _subBtnCtrl, _subBtnAdv;
        private Panel _subGfx, _subUp, _subCtrl, _subAdv;
        private Label _lblAutoSaved;

        // Display & Upscaling Controls
        private SegmentedControl _segUpscaler, _segReflex;
        private ModernDropdown _ddScale, _ddDlssPreset, _ddFgGen, _ddFgBackend, _ddSharpening;
        private AccentButton _btnDlDlss, _btnDlFsr;
        private Label _lblUpscalerRuntimeState;
        private SettingRowPanel _upFgBackendRow;

        // Controls
        private SegmentedControl _segPrompts;
        private ToggleSwitch _tgDualSense;

        // Display & Launcher + Engine INI
        private FlowLayoutPanel _gfxListHost, _advListHost;
        private TextBox _txtAdvSearch;
        private readonly List<SettingRowPanel> _iniRows = new List<SettingRowPanel>();
        private readonly Dictionary<string, AccentButton> _advCatButtons = new Dictionary<string, AccentButton>();
        private SegmentedControl _segConsole, _segDisplayMode, _segForceAf, _segAfterLaunch;
        private ModernDropdown _ddStreamBudget;
        private ToggleSwitch _tgOpt6Gb, _tgSkipIntro, _tgHdr, _tgForce60, _tgNoTearing, _tgTrainer, _tgStrictAlias, _tgRayTracing, _tgMon1080, _tgFgBoost, _tgEvenPace, _tgCrashRec, _tgPerfRec, _tgLightRt, _tgAhead;
        private Label _lblGameDirVal, _lblNvHeapVal, _lblPagefileVal, _lblAdvUpdateVal;
        private AccentButton _btnNvHeap, _btnPagefile, _btnAdvCheckUpdate;

        // Logs
        private TextBox _txtConsole;

        private readonly List<Label> _mutedLabels = new List<Label>();
        private readonly List<Label> _titleLabels = new List<Label>();
        private string _importedSaveNotice = "";

        public LauncherForm()
        {
            _natezeeRoot = ResolveNatezeeRoot();
            _configPath = Path.Combine(_natezeeRoot, "launcher-config.ini");
            _gpu = NativeApi.DetectPrimaryGpu();
            _nativeRes = NativeApi.GetCurrentResolution();
            _nativeHz = NativeApi.GetCurrentHz();
            _logicalCores = Environment.ProcessorCount;
            using (Graphics g = Graphics.FromHwnd(IntPtr.Zero)) { _dpi = Math.Max(1.0f, g.DpiX / 96.0f); }

            _cfg = LauncherConfig.Load(_configPath, _gpu, _nativeRes);
            _pal = _cfg.Theme == "light" ? Palette.Light() : Palette.Dark();
            _gameDir = LoadGameDir();
            TryAutoImportAppDataSaves();

            AutoScaleMode = AutoScaleMode.None;
            Text = "Nate Zee";
            Size = Z(940, 610);
            MinimumSize = Z(860, 560);
            StartPosition = FormStartPosition.CenterScreen;
            Font = new Font("Segoe UI", 9.1f);
            try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch { }

            BuildLayout();
            PopulateControls();
            LoadIniRows();
            RefreshReadiness();
            ApplyTheme();
            SwitchPage("Play");

            Shown += (s, e) => { _btnPlay.Focus(); StartNvHeapCheckAsync(); CheckForUpdatesAsync(false); };
            FormClosing += (s, e) => { RestoreDisplayIfSwitched(); CloseLogWriter(); };
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            NativeApi.SetTitleBarTheme(Handle, _pal.IsDark);
        }

        private static string ResolveNatezeeRoot()
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
            if (File.Exists(Path.Combine(exeDir, @"bin\natezee.exe"))) return exeDir;
            string parent = Directory.GetParent(exeDir) != null ? Directory.GetParent(exeDir).FullName : exeDir;
            if (File.Exists(Path.Combine(parent, @"bin\natezee.exe"))) return parent;
            if (File.Exists(@"D:\Natezee\bin\natezee.exe")) return @"D:\Natezee";
            return exeDir;
        }

        private string LoadGameDir()
        {
            string f = Path.Combine(_natezeeRoot, "game-dir.txt");
            if (!File.Exists(f)) return "";
            try
            {
                foreach (string line in File.ReadAllLines(f, Encoding.UTF8))
                {
                    string t = line.Trim().Trim('"').TrimEnd('\\');
                    if (t.Length > 0) return t;
                }
            }
            catch { }
            return "";
        }

        // ====================================================================
        // Main Shell: Top Navigation Bar + Bottom Hardware Bar (No Left Sidebar)
        // ====================================================================
        private void BuildLayout()
        {
            _topBar = new Panel { Dock = DockStyle.Top, Height = S(58) };
            _topBar.Paint += (s, e) =>
            {
                using (SolidBrush topLine = new SolidBrush(_pal.Accent))
                    e.Graphics.FillRectangle(topLine, 0, 0, _topBar.Width, Math.Max(2, S(2)));
                using (Pen p = new Pen(_pal.Border, 1))
                    e.Graphics.DrawLine(p, 0, _topBar.Height - 1, _topBar.Width, _topBar.Height - 1);
            };

            _brandLogoPanel = new Panel { Location = P(18, 12), Size = Z(34, 34) };
            _brandLogoPanel.Paint += (s, e) => Gfx.DrawEmblem(e.Graphics, new RectangleF(1, 1, _brandLogoPanel.Width - 2, _brandLogoPanel.Height - 2));

            _lblBrandMain = new Label { Text = "Nate Zee", Location = P(60, 10), AutoSize = true, Font = new Font("Segoe UI", 11.2f, FontStyle.Bold) };
            _titleLabels.Add(_lblBrandMain);

            _lblVersionCaption = new Label { Text = "v" + AppVersion, Location = P(61, 32), Size = Z(86, 15), AutoEllipsis = true, Font = new Font("Segoe UI", 7.6f) };
            _mutedLabels.Add(_lblVersionCaption);

            _navPlay = new NavButton("play", "Play", _dpi, 88) { Location = P(158, 10) };
            _navSetup = new NavButton("setup", "Setup", _dpi, 106) { Location = P(252, 10) };
            _navSettings = new NavButton("settings", "Settings", _dpi, 108) { Location = P(364, 10) };
            _navLogs = new NavButton("logs", "Logs", _dpi, 90) { Location = P(478, 10) };

            _navPlay.Click += (s, e) => SwitchPage("Play");
            _navSetup.Click += (s, e) => { RefreshReadiness(); SwitchPage("Setup"); };
            _navSettings.Click += (s, e) => SwitchPage("Settings");
            _navLogs.Click += (s, e) => SwitchPage("Logs");

            _btnCheckUpdate = new AccentButton("Check Update") { Location = P(700, 14), Size = Z(116, 30) };
            _btnCheckUpdate.Click += (s, e) => OnCheckUpdateClicked();
            _btnThemeToggle = new AccentButton("Dark") { Location = P(824, 14), Size = Z(94, 30) };
            _btnThemeToggle.Click += (s, e) =>
            {
                _cfg.Theme = _pal.IsDark ? "light" : "dark";
                _pal = _cfg.Theme == "light" ? Palette.Light() : Palette.Dark();
                SaveConfigSilent();
                ApplyTheme();
            };

            _topBar.Controls.AddRange(new Control[] { _brandLogoPanel, _lblBrandMain, _lblVersionCaption, _navPlay, _navSetup, _navSettings, _navLogs, _btnCheckUpdate, _btnThemeToggle });
            _topBar.Resize += (s, e) =>
            {
                int rightMargin = S(18);
                _btnThemeToggle.Left = Math.Max(S(680), _topBar.ClientSize.Width - _btnThemeToggle.Width - rightMargin);
                _btnCheckUpdate.Left = _btnThemeToggle.Left - _btnCheckUpdate.Width - S(8);
            };

            _bottomBar = new Panel { Dock = DockStyle.Bottom, Height = S(34), Padding = new Padding(S(18), 0, S(18), 0) };
            _bottomBar.Paint += (s, e) =>
            {
                using (Pen p = new Pen(_pal.Border, 1)) e.Graphics.DrawLine(p, 0, 0, _bottomBar.Width, 0);
            };
            _lblFactsBar = new Label { Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft, AutoEllipsis = true, Font = new Font("Segoe UI", 8.1f) };
            _lblReadinessPill = new Label { Dock = DockStyle.Right, Width = S(150), TextAlign = ContentAlignment.MiddleRight, Font = new Font("Segoe UI", 8.2f, FontStyle.Bold), Cursor = Cursors.Hand, Tag = "status_ok", Text = "\u25CF  Ready" };
            _lblReadinessPill.Click += (s, e) => { RefreshReadiness(); SwitchPage("Setup"); };
            _mutedLabels.Add(_lblFactsBar);
            _bottomBar.Controls.Add(_lblFactsBar);
            _bottomBar.Controls.Add(_lblReadinessPill);

            _contentHost = new Panel { Dock = DockStyle.Fill, Padding = new Padding(S(22), S(16), S(22), S(16)) };
            BuildPlayPage();
            BuildSetupPage();
            BuildSettingsPage();
            BuildLogsPage();

            _contentHost.Controls.AddRange(new Control[] { _pagePlay, _pageSetup, _pageSettings, _pageLogs });
            Controls.Add(_contentHost);
            Controls.Add(_bottomBar);
            Controls.Add(_topBar);
        }

        private CardPanel MakeBentoTile(string title, string desc, Control ctrl, out Label descLbl)
        {
            CardPanel tile = new CardPanel { Dock = DockStyle.Fill, Margin = new Padding(S(6)), Padding = new Padding(S(16), S(12), S(16), S(12)), Pal = _pal };
            Label lblTitle = new Label { Text = title, UseMnemonic = false, Dock = DockStyle.Top, Height = S(21), Font = new Font("Segoe UI", 9.6f, FontStyle.Bold), AutoEllipsis = true };
            _titleLabels.Add(lblTitle);
            descLbl = new Label { Text = desc, UseMnemonic = false, Dock = DockStyle.Top, Height = S(18), Font = new Font("Segoe UI", 8.0f), AutoEllipsis = true };
            _mutedLabels.Add(descLbl);
            Panel ctrlHost = new Panel { Dock = DockStyle.Fill, BackColor = Color.Transparent };
            ctrl.Location = P(0, 10);
            ctrlHost.Controls.Add(ctrl);
            ctrlHost.Resize += (s, e) => { ctrl.Top = Math.Max(S(4), (ctrlHost.ClientSize.Height - ctrl.Height) / 2); };
            tile.Controls.Add(ctrlHost);
            tile.Controls.Add(descLbl);
            tile.Controls.Add(lblTitle);
            return tile;
        }

        // ====================================================================
        // Page 1: PLAY (Compact Launch Strip + 2x3 Tuning Grid)
        // ====================================================================
        private void BuildPlayPage()
        {
            _pagePlay = new Panel { Dock = DockStyle.Fill };

            // 1. Compact Action Hero Strip
            _cardHero = MakeCard(true, S(88));
            _cardHero.Dock = DockStyle.Top;

            Label lblHero = new Label { Text = "Grand Theft Auto VI", Location = P(20, 15), AutoSize = true, Font = new Font("Segoe UI", 14.0f, FontStyle.Bold) };
            _titleLabels.Add(lblHero);

            _lblHeroStatus = new Label { Text = "", Location = P(20, 46), Size = Z(430, 18), AutoEllipsis = true, Font = new Font("Segoe UI", 8.4f) };
            _progPreload = new ProgressBar { Location = P(20, 68), Size = Z(280, 7), Style = ProgressBarStyle.Continuous, Visible = false };
            _lblPreloadStat = new Label { Text = "", Location = P(310, 62), Size = Z(140, 18), Font = new Font("Segoe UI", 8.1f), Visible = false };
            _mutedLabels.Add(_lblHeroStatus);
            _mutedLabels.Add(_lblPreloadStat);

            _btnMissingFix = new AccentButton("Fix Setup") { Location = P(450, 27), Size = Z(142, 34), Visible = false };
            _btnMissingFix.Click += (s, e) => HandleMissingFixClick();

            _btnPreload = new AccentButton("Compile Shaders") { Location = P(600, 27), Size = Z(134, 34) };
            _btnPreload.Click += (s, e) => LaunchGame(true);

            _btnPlay = new AccentButton("\u25B6   PLAY", true) { Location = P(744, 24), Size = Z(148, 40) };
            _btnPlay.Click += (s, e) => LaunchGame(false);

            _btnStop = new AccentButton("\u25A0  STOP") { Location = P(744, 24), Size = Z(148, 40), DangerStyle = true, Visible = false };
            _btnStop.Click += (s, e) => StopActiveProcess();

            _cardHero.Controls.AddRange(new Control[] { lblHero, _lblHeroStatus, _progPreload, _lblPreloadStat, _btnMissingFix, _btnPreload, _btnPlay, _btnStop });
            _cardHero.Resize += (s, e) =>
            {
                int r = _cardHero.ClientSize.Width - S(18);
                _btnPlay.Left = r - _btnPlay.Width;
                _btnStop.Left = _btnPlay.Left;
                _btnPreload.Left = _btnPlay.Left - _btnPreload.Width - S(10);
                _btnMissingFix.Left = _btnPreload.Left - _btnMissingFix.Width - S(10);
                _lblHeroStatus.Width = Math.Max(S(200), _btnMissingFix.Left - S(32));
            };

            // 2. 2x3 Tuning Grid (Zero-scroll, Hardware Tuning Deck aesthetic)
            _bentoGrid = new TableLayoutPanel
            {
                Dock = DockStyle.Fill,
                ColumnCount = 2,
                RowCount = 3,
                Padding = new Padding(0),
                Margin = new Padding(0)
            };
            _bentoGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50f));
            _bentoGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50f));
            _bentoGrid.RowStyles.Add(new RowStyle(SizeType.Percent, 33.333f));
            _bentoGrid.RowStyles.Add(new RowStyle(SizeType.Percent, 33.333f));
            _bentoGrid.RowStyles.Add(new RowStyle(SizeType.Percent, 33.334f));

            List<string> resItems = new List<string> { string.Format("{0}x{1}", _nativeRes.Width, _nativeRes.Height), "1920x1080", "2560x1440", "3440x1440", "3840x2160", "1664x936", "1280x720" }
                .Distinct(StringComparer.OrdinalIgnoreCase).ToList();
            _qRes = new ModernDropdown(resItems, _dpi, 200, true);
            _qFps = new SegmentedControl(new[] { "30", "40", "45", "60", "Uncap" }, _dpi);
            _qUpscaler = new SegmentedControl(new[] { "dlss", "fsr", "off" }, _dpi);
            _qScale = new ModernDropdown(new[] { "0.50", "0.5333", "0.58", "0.667", "0.77", "1.00" }, _dpi, 128, true);
            _qFg = new SegmentedControl(new[] { "off", "2x", "3x", "4x", "5x" }, _dpi);
            _qTex = new SegmentedControl(new[] { "full", "1 level down", "2 levels down" }, _dpi);
            _qOpt6Gb = new ToggleSwitch(_dpi);

            Panel upBox = new Panel { Size = new Size(_qUpscaler.Width + _qScale.Width + S(8), _qUpscaler.Height), BackColor = Color.Transparent };
            _qUpscaler.Location = new Point(0, 0);
            _qScale.Location = new Point(_qUpscaler.Width + S(8), 0);
            upBox.Controls.AddRange(new Control[] { _qUpscaler, _qScale });

            Label d1, d2, d3, d5, d6;
            _bentoGrid.Controls.Add(MakeBentoTile("Resolution", "Output display resolution", _qRes, out d1), 0, 0);
            _bentoGrid.Controls.Add(MakeBentoTile("Frame Rate Cap", "Target FPS ceiling (Uncap = 240)", _qFps, out d2), 1, 0);
            _bentoGrid.Controls.Add(MakeBentoTile("Upscaler & Render Scale", "0.50 Performance \u00B7 0.58 Balanced \u00B7 0.667 Quality", upBox, out d3), 0, 1);
            _bentoGrid.Controls.Add(MakeBentoTile("Frame Generation", GetFgSummaryDesc(), _qFg, out _lblFgTileDesc), 1, 1);
            _bentoGrid.Controls.Add(MakeBentoTile("Texture Detail", "In-game texture mip level (full recommended)", _qTex, out d5), 0, 2);
            _bentoGrid.Controls.Add(MakeBentoTile("6 GB VRAM Optimization", "Saves ~420 MB VRAM on 6 GB GPUs (0% quality loss)", _qOpt6Gb, out d6), 1, 2);

            _qRes.SelectedChanged += (s, e) => { if (!_loadingUi) { _cfg.Resolution = _qRes.SelectedValue; SaveConfigSilent(); } };
            _qFps.SelectedChanged += (s, e) => { if (!_loadingUi) { _cfg.FpsCap = _qFps.SelectedValue; SaveConfigSilent(); } };
            _qUpscaler.SelectedChanged += (s, e) => { if (!_loadingUi) { _cfg.Upscaler = _qUpscaler.SelectedValue; _segUpscaler.SelectedValue = _cfg.Upscaler; SaveConfigSilent(); RefreshReadiness(); } };
            _qScale.SelectedChanged += (s, e) => { if (!_loadingUi) { _cfg.UpscalerScale = _qScale.SelectedValue; _ddScale.SelectedValue = _cfg.UpscalerScale; SaveConfigSilent(); } };
            _qFg.SelectedChanged += (s, e) =>
            {
                if (_loadingUi) return;
                _cfg.FrameGen = _qFg.SelectedValue;
                NormalizeFgBackendFor3x();
                _loadingUi = true;
                _ddFgGen.SelectedValue = _cfg.FrameGen;
                _ddFgBackend.SelectedValue = _cfg.FrameGenerator;
                _loadingUi = false;
                SaveConfigSilent();
                RefreshReadiness();
            };
            _qTex.SelectedChanged += (s, e) =>
            {
                if (_loadingUi) return;
                GameSettingsIni.SetSingleKey(GameSettingsIni.GetPath(_natezeeRoot), "texture_detail", _qTex.SelectedValue);
                LoadIniRows();
            };
            _qOpt6Gb.CheckedChanged += (s, e) => { if (!_loadingUi) ApplyOptimize6GbToggle(_qOpt6Gb.Checked); };

            _pagePlay.Controls.Add(_bentoGrid);
            _pagePlay.Controls.Add(MakeSpacer(S(10)));
            _pagePlay.Controls.Add(_cardHero);
        }

        // ====================================================================
        // Page 2: PC SETUP (Dedicated System Readiness, Runtimes & Maintenance)
        // ====================================================================
        private void BuildSetupPage()
        {
            _pageSetup = new Panel { Dock = DockStyle.Fill, Visible = false };

            CardPanel topCard = MakeCard(true, S(84));
            topCard.Dock = DockStyle.Top;
            Label lblTitle = new Label { Text = "PC Setup & Readiness", UseMnemonic = false, Location = P(20, 14), AutoSize = true, Font = new Font("Segoe UI", 12.0f, FontStyle.Bold) };
            _titleLabels.Add(lblTitle);
            _lblSetupSummary = new Label { Text = "Checking system configuration...", Location = P(20, 42), Size = Z(430, 22), AutoEllipsis = true, Font = new Font("Segoe UI", 8.6f) };
            _mutedLabels.Add(_lblSetupSummary);
            _btnFixAllSetup = new AccentButton("Fix Recommended", true) { Location = P(510, 24), Size = Z(168, 34) };
            _btnFixAllSetup.Click += (s, e) => FixAllRecommendedSetup();
            topCard.Controls.AddRange(new Control[] { lblTitle, _lblSetupSummary, _btnFixAllSetup });
            topCard.Resize += (s, e) => { _btnFixAllSetup.Left = Math.Max(S(360), topCard.ClientSize.Width - _btnFixAllSetup.Width - S(18)); };

            CardPanel listCard = MakeCard(false, S(380));
            listCard.Dock = DockStyle.Fill;
            listCard.Padding = new Padding(S(4));
            FlowLayoutPanel flp = MakeRowsHost(listCard);

            Panel folderBox = new Panel { Size = Z(290, 30), BackColor = Color.Transparent };
            _lblGameDirVal = new Label { Text = _gameDir, Location = P(0, 6), Size = Z(194, 20), AutoEllipsis = true, TextAlign = ContentAlignment.MiddleRight, Font = new Font("Segoe UI", 8.2f) };
            _mutedLabels.Add(_lblGameDirVal);
            AccentButton bBrowse = new AccentButton("Browse...") { Location = P(202, 0), Size = Z(88, 30) };
            bBrowse.Click += (s, e) => BrowseGameFolder();
            folderBox.Controls.AddRange(new Control[] { _lblGameDirVal, bBrowse });

            Panel rtBox = new Panel { Size = Z(330, 30), BackColor = Color.Transparent };
            _lblUpscalerRuntimeState = new Label { Text = "", Location = P(0, 6), Size = Z(114, 18), TextAlign = ContentAlignment.MiddleRight, AutoEllipsis = true, Font = new Font("Segoe UI", 8.0f) };
            _mutedLabels.Add(_lblUpscalerRuntimeState);
            _btnDlDlss = new AccentButton("Download DLSS") { Location = P(120, 0), Size = Z(104, 30) };
            _btnDlFsr = new AccentButton("Download FSR") { Location = P(230, 0), Size = Z(100, 30) };
            _btnDlDlss.Click += (s, e) => PromptAndDownloadDlss();
            _btnDlFsr.Click += (s, e) => StartRuntimeDownload(false, false, true);
            rtBox.Controls.AddRange(new Control[] { _lblUpscalerRuntimeState, _btnDlDlss, _btnDlFsr });

            Panel gpuBox = new Panel { Size = Z(290, 30), BackColor = Color.Transparent };
            _lblGpuPrefVal = new Label { Text = "Checking...", Location = P(0, 6), Size = Z(134, 20), AutoEllipsis = true, TextAlign = ContentAlignment.MiddleRight, Font = new Font("Segoe UI", 8.2f) };
            _mutedLabels.Add(_lblGpuPrefVal);
            AccentButton bGpuPref = new AccentButton("Set High-Perf GPU") { Location = P(142, 0), Size = Z(148, 30) };
            bGpuPref.Click += (s, e) => ApplyWindowsHighPerfGpuPref();
            gpuBox.Controls.AddRange(new Control[] { _lblGpuPrefVal, bGpuPref });

            Panel nvHeapBox = new Panel { Size = Z(290, 30), BackColor = Color.Transparent };
            _lblNvHeapVal = new Label { Text = "Checking...", Location = P(0, 6), Size = Z(134, 20), AutoEllipsis = true, TextAlign = ContentAlignment.MiddleRight, Font = new Font("Segoe UI", 8.2f) };
            _mutedLabels.Add(_lblNvHeapVal);
            _btnNvHeap = new AccentButton("Set Shader Heap") { Location = P(142, 0), Size = Z(148, 30) };
            _btnNvHeap.Click += (s, e) => ApplyNvShaderHeap();
            nvHeapBox.Controls.AddRange(new Control[] { _lblNvHeapVal, _btnNvHeap });

            Panel pagefileBox = new Panel { Size = Z(290, 30), BackColor = Color.Transparent };
            _lblPagefileVal = new Label { Text = "Checking...", Location = P(0, 6), Size = Z(134, 20), AutoEllipsis = true, TextAlign = ContentAlignment.MiddleRight, Font = new Font("Segoe UI", 8.2f) };
            _mutedLabels.Add(_lblPagefileVal);
            _btnPagefile = new AccentButton("Fix Pagefile") { Location = P(142, 0), Size = Z(148, 30) };
            _btnPagefile.Click += (s, e) => ApplyPagefileFix();
            pagefileBox.Controls.AddRange(new Control[] { _lblPagefileVal, _btnPagefile });

            Panel savesBox = new Panel { Size = Z(290, 30), BackColor = Color.Transparent };
            _lblSavesVal = new Label { Text = "", Location = P(0, 6), Size = Z(134, 20), AutoEllipsis = true, TextAlign = ContentAlignment.MiddleRight, Font = new Font("Segoe UI", 8.2f) };
            _mutedLabels.Add(_lblSavesVal);
            AccentButton bImportSaves = new AccentButton("Import Saves...") { Location = P(142, 0), Size = Z(148, 30) };
            bImportSaves.Click += (s, e) => ImportSavesFromFolder();
            savesBox.Controls.AddRange(new Control[] { _lblSavesVal, bImportSaves });

            Panel cacheBox = new Panel { Size = Z(290, 30), BackColor = Color.Transparent };
            _lblCacheVal = new Label { Text = "", Location = P(0, 6), Size = Z(134, 20), AutoEllipsis = true, TextAlign = ContentAlignment.MiddleRight, Font = new Font("Segoe UI", 8.2f) };
            _mutedLabels.Add(_lblCacheVal);
            AccentButton bClearCache = new AccentButton("Clear Shader Cache") { Location = P(142, 0), Size = Z(148, 30) };
            bClearCache.Click += (s, e) => { ClearCompiledShaderCache(); RefreshReadiness(); };
            cacheBox.Controls.AddRange(new Control[] { _lblCacheVal, bClearCache });

            Panel updateBox = new Panel { Size = Z(290, 30), BackColor = Color.Transparent };
            _lblAdvUpdateVal = new Label { Text = _pendingUpdate != null ? ("New: " + _pendingUpdate.TagName) : ("v" + AppVersion), Location = P(0, 6), Size = Z(134, 20), AutoEllipsis = true, TextAlign = ContentAlignment.MiddleRight, Font = new Font("Segoe UI", 8.2f) };
            _mutedLabels.Add(_lblAdvUpdateVal);
            _btnAdvCheckUpdate = new AccentButton(_pendingUpdate != null ? "Update Now" : "Check Update") { Location = P(142, 0), Size = Z(148, 30) };
            _btnAdvCheckUpdate.Click += (s, e) => OnCheckUpdateClicked();
            updateBox.Controls.AddRange(new Control[] { _lblAdvUpdateVal, _btnAdvCheckUpdate });

            AddRow(flp, "Game Directory", "Folder containing game_scarlett_master.exe.", folderBox);
            AddRow(flp, "Upscaler DLLs", "SHA-256 verified NVIDIA DLSS & AMD FSR DLLs in bin\\.", rtBox);
            AddRow(flp, "Windows GPU Preference", "Force discrete GPU (High Performance) for natezee.exe.", gpuBox);
            if (_gpu.IsNvidia) AddRow(flp, "NVIDIA Shader Heap", "Raise driver shader heap (1024+ MiB) to prevent 0x887A0005 crashes.", nvHeapBox);
            AddRow(flp, "Windows Pagefile", "Virtual memory commit limit (>= 28 GB total recommended on <= 16 GB RAM).", pagefileBox);
            AddRow(flp, "Import Saves", "Copy saves from another game data folder (auto-backups current saves).", savesBox);
            AddRow(flp, "Updates", "Check GitHub for a new version (keeps saves and settings).", updateBox);
            AddRow(flp, "Shader Cache", "Delete old compiled shaders & driver PSO blobs (keeps saves & settings).", cacheBox);

            _pageSetup.Controls.Add(listCard);
            _pageSetup.Controls.Add(MakeSpacer(S(14)));
            _pageSetup.Controls.Add(topCard);
        }

        // ====================================================================
        // Page 3: SETTINGS (4 Focused Tabs + Instant Auto-Save)
        // ====================================================================
        private void BuildSettingsPage()
        {
            _pageSettings = new Panel { Dock = DockStyle.Fill, Visible = false };

            Panel subBar = new Panel { Dock = DockStyle.Top, Height = S(42) };
            _subBtnUp = new AccentButton("Display & Upscaling") { Location = P(0, 4), Size = Z(148, 32) };
            _subBtnGfx = new AccentButton("Graphics") { Location = P(156, 4), Size = Z(98, 32) };
            _subBtnCtrl = new AccentButton("Controls") { Location = P(262, 4), Size = Z(96, 32) };
            _subBtnAdv = new AccentButton("Engine INI") { Location = P(366, 4), Size = Z(104, 32) };

            _lblAutoSaved = new Label { Text = "\u25CF  Auto-saved", Tag = "status_ok", Location = P(560, 11), Size = Z(110, 20), TextAlign = ContentAlignment.MiddleRight, Font = new Font("Segoe UI", 8.2f) };
            subBar.Resize += (s, e) => { _lblAutoSaved.Left = Math.Max(S(480), subBar.ClientSize.Width - _lblAutoSaved.Width); };

            _subBtnUp.Click += (s, e) => SwitchSettingsSub("up");
            _subBtnGfx.Click += (s, e) => { LoadIniRows(); SwitchSettingsSub("gfx"); };
            _subBtnCtrl.Click += (s, e) => SwitchSettingsSub("ctrl");
            _subBtnAdv.Click += (s, e) => { EnsureAdvancedBuilt(); LoadIniRows(); SwitchSettingsSub("adv"); };

            subBar.Controls.AddRange(new Control[] { _subBtnUp, _subBtnGfx, _subBtnCtrl, _subBtnAdv, _lblAutoSaved });

            Panel host = new Panel { Dock = DockStyle.Fill, Padding = new Padding(0, S(8), 0, 0) };
            BuildSubUpscaling();
            BuildSubGraphics();
            BuildSubControls();
            BuildSubAdvanced();

            host.Controls.AddRange(new Control[] { _subUp, _subGfx, _subCtrl, _subAdv });
            _pageSettings.Controls.Add(host);
            _pageSettings.Controls.Add(subBar);
        }

        private void BuildSubGraphics()
        {
            _subGfx = new Panel { Dock = DockStyle.Fill, Visible = false };
            CardPanel card = MakeCard(false, S(440));
            card.Dock = DockStyle.Fill;
            card.Padding = new Padding(S(4));
            _gfxListHost = MakeRowsHost(card);
            foreach (SettingDef def in SettingsCatalog.MainGraphicsDefs)
            {
                SettingRowPanel row = CreateAutoSaveIniRow(def);
                _iniRows.Add(row);
                _gfxListHost.Controls.Add(row);
            }
            _subGfx.Controls.Add(card);
        }

        private void BuildSubUpscaling()
        {
            _subUp = new Panel { Dock = DockStyle.Fill };
            CardPanel card = MakeCard(false, S(440));
            card.Dock = DockStyle.Fill;
            card.Padding = new Padding(S(4));
            FlowLayoutPanel flp = MakeRowsHost(card);

            _segUpscaler = new SegmentedControl(new[] { "dlss", "fsr", "dittosr", "off" }, _dpi);
            _ddScale = new ModernDropdown(new[] { "0.333", "0.50", "0.5333", "0.58", "0.667", "0.77", "1.00" }, _dpi, 155, true);
            _ddDlssPreset = new ModernDropdown(new[] { "M", "K", "L", "J", "E", "Default" }, _dpi, 140);
            _ddFgGen = new ModernDropdown(new[] { "off", "2x", "3x", "4x", "5x" }, _dpi, 140);
            _ddFgBackend = new ModernDropdown(new[] { "Auto", "dlss", "mvfg", "fsr", "ditto" }, _dpi, 155);
            _segReflex = new SegmentedControl(new[] { "Auto", "off", "on", "boost" }, _dpi);
            _ddSharpening = new ModernDropdown(new[] { "off", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0" }, _dpi, 140);

            _segConsole = new SegmentedControl(new[] { "series-s", "series-x" }, _dpi);
            _segDisplayMode = new SegmentedControl(new[] { "borderless", "fullscreen", "windowed" }, _dpi);
            _segForceAf = new SegmentedControl(new[] { "16", "8", "4", "0" }, _dpi);
            _segAfterLaunch = new SegmentedControl(new[] { "minimize", "close", "keep" }, _dpi);
            _ddStreamBudget = new ModernDropdown(new[] { "Auto", "2048", "2560", "3072", "3584", "4096" }, _dpi, 140, true);
            _tgOpt6Gb = new ToggleSwitch(_dpi);
            _tgSkipIntro = new ToggleSwitch(_dpi);
            _tgHdr = new ToggleSwitch(_dpi);
            _tgForce60 = new ToggleSwitch(_dpi);
            _tgNoTearing = new ToggleSwitch(_dpi);
            _tgTrainer = new ToggleSwitch(_dpi);
            _tgStrictAlias = new ToggleSwitch(_dpi);
            _tgRayTracing = new ToggleSwitch(_dpi);
            _tgMon1080 = new ToggleSwitch(_dpi);
            _tgFgBoost = new ToggleSwitch(_dpi);
            _tgEvenPace = new ToggleSwitch(_dpi);
            _tgCrashRec = new ToggleSwitch(_dpi);
            _tgPerfRec = new ToggleSwitch(_dpi);
            _tgLightRt = new ToggleSwitch(_dpi);
            _tgAhead = new ToggleSwitch(_dpi);
            AccentButton btnSpeed = new AccentButton("Apply") { Size = Z(142, 30) };
            btnSpeed.Click += (s, e) => ApplySpeedPreset();

            AddRow(flp, "40 FPS Preset", "For 6 GB cards: 1080p, upscaling at 0.50, 40 cap, frame gen and ray tracing off.", btnSpeed);
            AddRow(flp, "Upscaler", "NVIDIA DLSS, AMD/Universal FSR, DittoSR, or Off.", _segUpscaler);
            AddRow(flp, "Render Scale", "0.50 Performance, 0.58 Balanced, 0.667 Quality, 1.00 Native.", _ddScale);
            AddRow(flp, "DLSS Preset", "DLSS model preset (M for RTX 40/50, E recommended on RTX 20/30).", _ddDlssPreset);
            AddRow(flp, "Frame Generation", "2x = standard FG, 3x = MFG Unlocker (experimental).", _ddFgGen);
            _upFgBackendRow = new SettingRowPanel("", "", "Frame Generator", "Auto: 2x=DLSS (RTX 40/50), 3x=MVFG (Unlocker), FSR elsewhere.", _dpi) { Width = S(680), Pal = _pal };
            _upFgBackendRow.AttachControl(_ddFgBackend);
            flp.Controls.Add(_upFgBackendRow);
            AddRow(flp, "NVIDIA Reflex", "Auto = ON with Frame Gen, OFF in Native (avoids frametime jitter).", _segReflex);
            AddRow(flp, "Sharpening", "Post-upscale sharpening strength.", _ddSharpening);

            AddRow(flp, "1080p Monitor Mode", "Switch the main monitor to 1920x1080 while playing, auto-restore on exit.", _tgMon1080);
            AddRow(flp, "Frame Gen Boost", "Keep the card busy between frames: more real fps, slightly more input delay.", _tgFgBoost);
            AddRow(flp, "Even Frame Pacing", "Space real frames evenly, for less stutter.", _tgEvenPace);
            AddRow(flp, "Crash Recorder", "Log what the card was doing when it crashes (a little slower).", _tgCrashRec);
            AddRow(flp, "Performance Recorder", "Log which parts of a frame cost the card most (a little slower).", _tgPerfRec);
            AddRow(flp, "Lighter Ray Tracing", "Fewer light rays. Faster, but light can trail or shimmer. Needs a restart.", _tgLightRt);
            AddRow(flp, "Extra Render Thread", "Sends work to the card from its own thread, to free the game's main thread.", _tgAhead);
            AddRow(flp, "Ray Tracing", "Off = less CPU, GPU and VRAM, but indoor lighting can look wrong. Needs a restart.", _tgRayTracing);
            AddRow(flp, "6 GB VRAM Optimization", "Tier-A heap tuning + 1080p UI target + Series S (~420 MB VRAM saved).", _tgOpt6Gb);
            AddRow(flp, "Console Profile", "Emulated console target (Series S recommended on <= 6 GB VRAM).", _segConsole);
            AddRow(flp, "Display Mode", "Borderless, fullscreen, or windowed.", _segDisplayMode);
            AddRow(flp, "Anisotropic Filtering", "Texture sharpness at oblique angles (0 = default).", _segForceAf);
            AddRow(flp, "HDR Output", "Enable HDR10 on HDR displays.", _tgHdr);
            AddRow(flp, "Temporary 60 Hz", "Switch high-Hz display to 60 Hz while playing, auto-restore on exit.", _tgForce60);
            AddRow(flp, "No Tearing (VSync)", "Disable DXGI tearing (NATEZEE_NO_TEARING=1); eliminates mid-screen tear on 60 Hz.", _tgNoTearing);
            AddRow(flp, "Skip Intro Video", "Boot straight to the title screen.", _tgSkipIntro);
            AddRow(flp, "On Launch", "What Nate Zee does after launching the game.", _segAfterLaunch);
            AddRow(flp, "In-Game Trainer", "Enable trainer menu in F10 overlay.", _tgTrainer);
            AddRow(flp, "Stream Budget (MB)", "Streaming memory limit (Auto adapts dynamically).", _ddStreamBudget);
            AddRow(flp, "Water Halo Alias Fix", "Strict tiled memory aliasing for beach/water artifacts (uses more VRAM).", _tgStrictAlias);

            EventHandler sync = (s, e) =>
            {
                if (_loadingUi) return;
                _cfg.Upscaler = _segUpscaler.SelectedValue;
                _cfg.UpscalerScale = _ddScale.SelectedValue;
                _cfg.DlssPreset = _ddDlssPreset.SelectedValue;
                _cfg.FrameGen = _ddFgGen.SelectedValue;
                bool blockedDlss3x = (_cfg.FrameGen != "off" && _cfg.FrameGen != "2x" && string.Equals(_ddFgBackend.SelectedValue, "dlss", StringComparison.OrdinalIgnoreCase));
                _cfg.FrameGenerator = blockedDlss3x ? "mvfg" : _ddFgBackend.SelectedValue;

                _cfg.Console = _segConsole.SelectedValue;
                _cfg.DisplayMode = _segDisplayMode.SelectedValue;
                _cfg.ForceAf = _segForceAf.SelectedValue;
                _cfg.AfterLaunch = _segAfterLaunch.SelectedValue;
                _cfg.StreamBudget = _ddStreamBudget.SelectedValue;
                _cfg.SkipIntro = _tgSkipIntro.Checked;
                _cfg.HdrOutput = _tgHdr.Checked;
                _cfg.Force60Hz = _tgForce60.Checked;
                _cfg.NoTearing = _tgNoTearing.Checked;
                _cfg.Trainer = _tgTrainer.Checked;
                _cfg.StrictTiledAlias = _tgStrictAlias.Checked;
                _cfg.RayTracing = _tgRayTracing.Checked;
                _cfg.Monitor1080p = _tgMon1080.Checked;
                _cfg.FgBoost = _tgFgBoost.Checked;
                _cfg.EvenPace = _tgEvenPace.Checked;
                _cfg.CrashRecorder = _tgCrashRec.Checked;
                _cfg.PerfRecorder = _tgPerfRec.Checked;
                _cfg.LightRt = _tgLightRt.Checked;
                _cfg.SubmitAhead = _tgAhead.Checked;
                _cfg.Reflex = _segReflex.SelectedValue;
                _cfg.Sharpening = _ddSharpening.SelectedValue;

                _loadingUi = true;
                _ddFgBackend.SelectedValue = _cfg.FrameGenerator;
                _qUpscaler.SelectedValue = _cfg.Upscaler == "dittosr" ? "dlss" : _cfg.Upscaler;
                _qScale.SelectedValue = _cfg.UpscalerScale;
                _qFg.SelectedValue = _cfg.FrameGen;
                _loadingUi = false;

                if (blockedDlss3x && s == _ddFgBackend)
                    MessageBox.Show("DLSS Frame Gen only supports 2x on RTX 40 GPUs. Switched to MVFG (MFG Unlocker) for 3x.", "Nate Zee — Frame Generation", MessageBoxButtons.OK, MessageBoxIcon.Information);

                SaveConfigSilent();
                RefreshReadiness();
            };
            _segUpscaler.SelectedChanged += sync;
            _ddScale.SelectedChanged += sync;
            _ddDlssPreset.SelectedChanged += sync;
            _ddFgGen.SelectedChanged += sync;
            _ddFgBackend.SelectedChanged += sync;
            _segReflex.SelectedChanged += sync;
            _ddSharpening.SelectedChanged += sync;
            _tgOpt6Gb.CheckedChanged += (s, e) => { if (!_loadingUi) ApplyOptimize6GbToggle(_tgOpt6Gb.Checked); };
            _segConsole.SelectedChanged += sync;
            _segDisplayMode.SelectedChanged += sync;
            _segForceAf.SelectedChanged += sync;
            _segAfterLaunch.SelectedChanged += sync;
            _ddStreamBudget.SelectedChanged += sync;
            _tgSkipIntro.CheckedChanged += sync;
            _tgHdr.CheckedChanged += sync;
            _tgForce60.CheckedChanged += sync;
            _tgNoTearing.CheckedChanged += sync;
            _tgTrainer.CheckedChanged += sync;
            _tgStrictAlias.CheckedChanged += sync;
            _tgRayTracing.CheckedChanged += sync;
            _tgMon1080.CheckedChanged += sync;
            _tgFgBoost.CheckedChanged += sync;
            _tgEvenPace.CheckedChanged += sync;
            _tgCrashRec.CheckedChanged += sync;
            _tgPerfRec.CheckedChanged += sync;
            _tgLightRt.CheckedChanged += sync;
            _tgAhead.CheckedChanged += sync;

            _subUp.Controls.Add(card);
        }

        private void BuildSubControls()
        {
            _subCtrl = new Panel { Dock = DockStyle.Fill, Visible = false };
            CardPanel card = MakeCard(false, S(340));
            card.Dock = DockStyle.Fill;
            card.Padding = new Padding(S(4));
            FlowLayoutPanel flp = MakeRowsHost(card);

            _segPrompts = new SegmentedControl(new[] { "auto", "playstation", "xbox", "keys" }, _dpi);
            _tgDualSense = new ToggleSwitch(_dpi);
            AccentButton btnIni = new AccentButton("Edit controls.ini") { Size = Z(142, 30) };
            btnIni.Click += (s, e) => OpenControlsIni();

            AddRow(flp, "Button Prompts", "Controller or keyboard button icons shown in-game.", _segPrompts);
            AddRow(flp, "DualSense Triggers & Haptics", "PS5 DualSense adaptive triggers and vibration.", _tgDualSense);
            AddRow(flp, "Keybindings & Sensitivity", "Open controls.ini to customize mouse & keyboard keys.", btnIni);

            _segPrompts.SelectedChanged += (s, e) => { if (!_loadingUi) { _cfg.Prompts = _segPrompts.SelectedValue; SaveConfigSilent(); } };
            _tgDualSense.CheckedChanged += (s, e) => { if (!_loadingUi) { _cfg.DualSense = _tgDualSense.Checked; SaveConfigSilent(); } };

            _subCtrl.Controls.Add(card);
        }

        private void BuildSubAdvanced()
        {
            _subAdv = new Panel { Dock = DockStyle.Fill, Visible = false };

            Panel bar = new Panel { Dock = DockStyle.Top, Height = S(78) };
            _txtAdvSearch = new TextBox { Location = P(0, 4), Size = Z(310, 28), BorderStyle = BorderStyle.FixedSingle, Font = new Font("Segoe UI", 9f) };
            _txtAdvSearch.HandleCreated += (s, e) => NativeApi.SetCueBanner(_txtAdvSearch, "Search engine settings...");
            _txtAdvSearch.TextChanged += (s, e) => FilterAdvanced();

            AccentButton bReset = new AccentButton("Reset Graphics") { Location = P(320, 2), Size = Z(116, 32) };
            AccentButton bRestore = new AccentButton("Restore Backup") { Location = P(444, 2), Size = Z(120, 32) };
            bReset.Click += (s, e) => ResetAllIniDefaults();
            bRestore.Click += (s, e) => RestoreIniBackup();

            string[] cats = { "All", "Shadows", "Lighting", "World", "Textures", "Modified" };
            int cx = 0;
            foreach (string cat in cats)
            {
                string cap = cat;
                int bw = Math.Max(64, cat.Length * 7 + 22);
                AccentButton b = new AccentButton(cat) { Location = P(cx, 42), Size = Z(bw, 28), Primary = (cat == "All") };
                b.Click += (s, e) =>
                {
                    _advFilter = cap;
                    foreach (var kv in _advCatButtons) { kv.Value.Primary = (kv.Key == cap); kv.Value.Invalidate(); }
                    FilterAdvanced();
                };
                _advCatButtons[cat] = b;
                bar.Controls.Add(b);
                cx += bw + 6;
            }
            bar.Controls.AddRange(new Control[] { _txtAdvSearch, bReset, bRestore });

            CardPanel card = MakeCard(false, S(380));
            card.Dock = DockStyle.Fill;
            card.Padding = new Padding(S(4));
            _advListHost = MakeRowsHost(card);

            _subAdv.Controls.Add(card);
            _subAdv.Controls.Add(bar);
        }

        private void EnsureAdvancedBuilt()
        {
            if (_advancedBuilt) return;
            _advancedBuilt = true;
            _advListHost.SuspendLayout();

            foreach (SettingDef def in SettingsCatalog.AdvancedGraphicsDefs)
            {
                SettingRowPanel row = CreateAutoSaveIniRow(def);
                _iniRows.Add(row);
                _advListHost.Controls.Add(row);
            }

            _advListHost.ResumeLayout(true);
            ResizeFlowChildren(_advListHost);
            ApplyThemeRecursive(_advListHost);
        }

        private SettingRowPanel CreateAutoSaveIniRow(SettingDef def)
        {
            SettingRowPanel row = new SettingRowPanel(def.Key, def.Category, def.Label, def.About, _dpi) { Width = S(680), Pal = _pal };
            bool useSeg = def.Choices.Length <= 5 && def.Choices.Sum(c => c.Length) <= 34;

            Action<string> persist = (val) =>
            {
                if (_loadingUi) return;
                GameSettingsIni.SetSingleKey(GameSettingsIni.GetPath(_natezeeRoot), def.Key, val);
                if (def.Key.Equals("texture_detail", StringComparison.OrdinalIgnoreCase))
                    _qTex.SelectedValue = val == "default" ? "full" : val;
            };

            if (useSeg)
            {
                SegmentedControl seg = new SegmentedControl(def.Choices, _dpi) { Pal = _pal };
                seg.SelectedChanged += (s, e) =>
                {
                    row.IsModified = !string.Equals(seg.SelectedValue, "default", StringComparison.OrdinalIgnoreCase);
                    row.Invalidate();
                    persist(seg.SelectedValue);
                };
                row.GetValue = () => seg.SelectedValue;
                row.SetValue = (v) => { seg.SelectedValue = string.IsNullOrEmpty(v) ? "default" : v; row.IsModified = !string.Equals(seg.SelectedValue, "default", StringComparison.OrdinalIgnoreCase); row.Invalidate(); };
                row.AttachControl(seg);
            }
            else
            {
                ModernDropdown dd = new ModernDropdown(def.Choices, _dpi, 165) { Pal = _pal };
                dd.SelectedChanged += (s, e) =>
                {
                    row.IsModified = !string.Equals(dd.SelectedValue, "default", StringComparison.OrdinalIgnoreCase);
                    row.Invalidate();
                    persist(dd.SelectedValue);
                };
                row.GetValue = () => dd.SelectedValue;
                row.SetValue = (v) => { dd.SelectedValue = string.IsNullOrEmpty(v) ? "default" : v; row.IsModified = !string.Equals(dd.SelectedValue, "default", StringComparison.OrdinalIgnoreCase); row.Invalidate(); };
                row.AttachControl(dd);
            }
            return row;
        }

        private void FilterAdvanced()
        {
            if (!_advancedBuilt) return;
            string q = (_txtAdvSearch.Text ?? "").Trim().ToLowerInvariant();
            _advListHost.SuspendLayout();
            foreach (Control c in _advListHost.Controls)
            {
                SettingRowPanel row = c as SettingRowPanel;
                if (row == null) continue;
                bool catOk = _advFilter == "All"
                    || (_advFilter == "Modified" && row.IsModified)
                    || string.Equals(row.Category, _advFilter, StringComparison.OrdinalIgnoreCase);
                bool txtOk = q.Length == 0
                    || row.TitleText.ToLowerInvariant().Contains(q)
                    || row.SettingKey.ToLowerInvariant().Contains(q)
                    || row.DescText.ToLowerInvariant().Contains(q);
                row.Visible = catOk && txtOk;
            }
            _advListHost.ResumeLayout(true);
        }

        // ====================================================================
        // Page 3: LOGS
        // ====================================================================
        private void BuildLogsPage()
        {
            _pageLogs = new Panel { Dock = DockStyle.Fill, Visible = false };
            Panel bar = new Panel { Dock = DockStyle.Top, Height = S(42) };
            AccentButton bClr = new AccentButton("Clear") { Location = P(0, 4), Size = Z(82, 32) };
            AccentButton bCpy = new AccentButton("Copy") { Location = P(90, 4), Size = Z(82, 32) };
            AccentButton bDir = new AccentButton("Open Logs Folder") { Location = P(180, 4), Size = Z(140, 32) };
            bClr.Click += (s, e) => _txtConsole.Clear();
            bCpy.Click += (s, e) => { if (_txtConsole.TextLength > 0) Clipboard.SetText(_txtConsole.Text); };
            bDir.Click += (s, e) => OpenFolder(Path.Combine(_natezeeRoot, "logs"));
            bar.Controls.AddRange(new Control[] { bClr, bCpy, bDir });

            _txtConsole = new TextBox
            {
                Dock = DockStyle.Fill, Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Vertical,
                WordWrap = false, BorderStyle = BorderStyle.FixedSingle, Font = new Font("Consolas", 8.8f)
            };
            _pageLogs.Controls.Add(_txtConsole);
            _pageLogs.Controls.Add(bar);
        }

        // ====================================================================
        // Helpers, Theme & Sync
        // ====================================================================
        private CardPanel MakeCard(bool topAccentBar, int height) { return new CardPanel { Width = S(700), Height = height, TopAccentBar = topAccentBar, Pal = _pal }; }
        private Panel MakeSpacer(int h) { return new Panel { Dock = DockStyle.Top, Height = h, BackColor = Color.Transparent }; }

        private FlowLayoutPanel MakeRowsHost(Control parent)
        {
            FlowLayoutPanel flp = new FlowLayoutPanel { Dock = DockStyle.Fill, FlowDirection = FlowDirection.TopDown, WrapContents = false, AutoScroll = true, Padding = new Padding(0, 0, S(6), S(8)) };
            flp.HandleCreated += (s, e) => NativeApi.SetDarkScrollbar(flp.Handle, _pal.IsDark);
            flp.Resize += (s, e) => ResizeFlowChildren(flp);
            parent.Controls.Add(flp);
            return flp;
        }

        private void ResizeFlowChildren(FlowLayoutPanel flp)
        {
            int w = Math.Max(S(460), flp.ClientSize.Width - S(18));
            flp.SuspendLayout();
            foreach (Control c in flp.Controls) if (c.Width != w) c.Width = w;
            flp.ResumeLayout(false);
        }

        private void AddRow(FlowLayoutPanel host, string title, string desc, Control rightCtrl, bool compact = false)
        {
            SettingRowPanel row = new SettingRowPanel("", "", title, desc, _dpi, compact) { Width = S(680), Pal = _pal };
            row.AttachControl(rightCtrl);
            host.Controls.Add(row);
        }

        private void SwitchPage(string name)
        {
            _pagePlay.Visible = name == "Play";
            _pageSetup.Visible = name == "Setup";
            _pageSettings.Visible = name == "Settings";
            _pageLogs.Visible = name == "Logs";
            _navPlay.Active = name == "Play";
            _navSetup.Active = name == "Setup";
            _navSettings.Active = name == "Settings";
            _navLogs.Active = name == "Logs";
            _navPlay.Invalidate(); _navSetup.Invalidate(); _navSettings.Invalidate(); _navLogs.Invalidate();
            if (name == "Settings") SwitchSettingsSub("up");
        }

        private void SwitchSettingsSub(string sub)
        {
            _subUp.Visible = sub == "up";
            _subGfx.Visible = sub == "gfx";
            _subCtrl.Visible = sub == "ctrl";
            _subAdv.Visible = sub == "adv";
            _subBtnUp.Primary = sub == "up";
            _subBtnGfx.Primary = sub == "gfx";
            _subBtnCtrl.Primary = sub == "ctrl";
            _subBtnAdv.Primary = sub == "adv";
            _subBtnUp.Invalidate(); _subBtnGfx.Invalidate(); _subBtnCtrl.Invalidate(); _subBtnAdv.Invalidate();
        }

        private void ApplyTheme()
        {
            BackColor = _pal.Bg; ForeColor = _pal.Fg;
            _topBar.BackColor = _pal.BgElevated;
            _bottomBar.BackColor = _pal.BgElevated;
            _contentHost.BackColor = _pal.Bg;
            _pagePlay.BackColor = _pal.Bg; _pageSetup.BackColor = _pal.Bg; _pageSettings.BackColor = _pal.Bg; _pageLogs.BackColor = _pal.Bg;
            if (_bentoGrid != null) _bentoGrid.BackColor = _pal.Bg;
            _btnThemeToggle.Text = _pal.IsDark ? "Theme: Dark" : "Theme: Light";
            NativeApi.SetTitleBarTheme(Handle, _pal.IsDark);
            ApplyThemeRecursive(this);
            _topBar.Invalidate();
            _bottomBar.Invalidate();
            _brandLogoPanel.Invalidate();
        }

        private void ApplyThemeRecursive(Control root)
        {
            foreach (Control c in root.Controls)
            {
                if (c is NavButton) { ((NavButton)c).Pal = _pal; c.Invalidate(); }
                else if (c is AccentButton) { ((AccentButton)c).Pal = _pal; c.Invalidate(); }
                else if (c is ToggleSwitch) { ((ToggleSwitch)c).Pal = _pal; c.Invalidate(); }
                else if (c is SegmentedControl) { ((SegmentedControl)c).Pal = _pal; c.Invalidate(); }
                else if (c is ModernDropdown) { ((ModernDropdown)c).Pal = _pal; c.Invalidate(); }
                else if (c is CardPanel) { ((CardPanel)c).Pal = _pal; c.BackColor = _pal.BgElevated; c.Invalidate(); }
                else if (c is SettingRowPanel) { ((SettingRowPanel)c).Pal = _pal; c.BackColor = _pal.BgElevated; c.Invalidate(); }
                else if (c is TableLayoutPanel) { c.BackColor = _pal.Bg; }
                else if (c is TextBox) { c.BackColor = _pal.Surface; c.ForeColor = _pal.Fg; if (c.IsHandleCreated) NativeApi.SetDarkScrollbar(c.Handle, _pal.IsDark); }
                else if (c is FlowLayoutPanel) { c.BackColor = (c.Parent is CardPanel) ? _pal.BgElevated : _pal.Bg; if (c.IsHandleCreated) NativeApi.SetDarkScrollbar(c.Handle, _pal.IsDark); }
                else if (c is Label)
                {
                    if (c.Tag as string == "status_ok") c.ForeColor = _pal.Ok;
                    else if (c.Tag as string == "status_warn") c.ForeColor = _pal.Warn;
                    else if (_mutedLabels.Contains((Label)c)) c.ForeColor = _pal.FgMuted;
                    else c.ForeColor = _pal.Fg;
                }
                else if (c is Panel && c != _topBar && c != _bottomBar && c != _brandLogoPanel)
                {
                    c.BackColor = (c.Parent == _topBar || c.Parent == _bottomBar || c.Parent is CardPanel || c.Parent is SettingRowPanel) ? _pal.BgElevated : _pal.Bg;
                }
                ApplyThemeRecursive(c);
            }
        }

        private void NormalizeFgBackendFor3x()
        {
            if (_cfg.FrameGen != "off" && _cfg.FrameGen != "2x" && string.Equals(_cfg.FrameGenerator, "dlss", StringComparison.OrdinalIgnoreCase))
                _cfg.FrameGenerator = "Auto";
        }

        private string GetFgSummaryDesc()
        {
            if (_cfg.FrameGen == "off") return "Off (Native FPS).";
            string b = EffectiveFgBackend();
            if (_cfg.FrameGen != "2x")
                return string.Format("Active: {0} {1} (works on any card).", b.ToUpperInvariant(), _cfg.FrameGen);
            return string.Format("Active: {0} 2x.", b == "dlss" ? "DLSS FG" : b.ToUpperInvariant());
        }

        private void PopulateControls()
        {
            _loadingUi = true;
            try
            {
                NormalizeFgBackendFor3x();
                string res = (_cfg.Resolution == "Auto" || string.IsNullOrEmpty(_cfg.Resolution))
                    ? string.Format("{0}x{1}", _nativeRes.Width, _nativeRes.Height) : _cfg.Resolution;
                _qRes.SelectedValue = res;
                _qFps.SelectedValue = _cfg.FpsCap;
                _qUpscaler.SelectedValue = _cfg.Upscaler == "dittosr" ? "dlss" : _cfg.Upscaler;
                _qScale.SelectedValue = _cfg.UpscalerScale;
                _qFg.SelectedValue = _cfg.FrameGen;
                _qOpt6Gb.Checked = _cfg.Optimize6GbVram;

                _segUpscaler.SelectedValue = _cfg.Upscaler;
                _ddScale.SelectedValue = _cfg.UpscalerScale;
                _ddDlssPreset.SelectedValue = _cfg.DlssPreset;
                _ddFgGen.SelectedValue = _cfg.FrameGen;
                _ddFgBackend.SelectedValue = _cfg.FrameGenerator;
                _segReflex.SelectedValue = _cfg.Reflex;
                _ddSharpening.SelectedValue = _cfg.Sharpening;

                _tgOpt6Gb.Checked = _cfg.Optimize6GbVram;
                _segConsole.SelectedValue = _cfg.Console;
                _segDisplayMode.SelectedValue = _cfg.DisplayMode;
                _segForceAf.SelectedValue = _cfg.ForceAf;
                _segAfterLaunch.SelectedValue = _cfg.AfterLaunch;
                _ddStreamBudget.SelectedValue = _cfg.StreamBudget;
                _tgSkipIntro.Checked = _cfg.SkipIntro;
                _tgHdr.Checked = _cfg.HdrOutput;
                _tgForce60.Checked = _cfg.Force60Hz;
                _tgNoTearing.Checked = _cfg.NoTearing;
                _tgTrainer.Checked = _cfg.Trainer;
                _tgStrictAlias.Checked = _cfg.StrictTiledAlias;
                _tgRayTracing.Checked = _cfg.RayTracing;
                _tgMon1080.Checked = _cfg.Monitor1080p;
                _tgFgBoost.Checked = _cfg.FgBoost;
                _tgEvenPace.Checked = _cfg.EvenPace;
                _tgCrashRec.Checked = _cfg.CrashRecorder;
                _tgPerfRec.Checked = _cfg.PerfRecorder;
                _tgLightRt.Checked = _cfg.LightRt;
                _tgAhead.Checked = _cfg.SubmitAhead;

                _segPrompts.SelectedValue = _cfg.Prompts;
                _tgDualSense.Checked = _cfg.DualSense;
            }
            finally { _loadingUi = false; }
        }

        // One click: a 40 cap, the lighter engine options, and the title options that cost the card
        // most for the least change. Settings already lowered by hand are left alone.
        private void ApplySpeedPreset()
        {
            _cfg.FpsCap = "40";
            _cfg.Resolution = "1920x1080";
            _cfg.Monitor1080p = true;
            _cfg.Upscaler = _gpu.IsNvidia ? "dlss" : "fsr";
            _cfg.UpscalerScale = "0.50";
            _cfg.FrameGen = "off";
            _cfg.RayTracing = false;
            _cfg.Optimize6GbVram = true;
            _cfg.LightRt = true;
            _cfg.SubmitAhead = true;
            _cfg.EvenPace = true;
            SaveConfigSilent();
            string ini = GameSettingsIni.GetPath(_natezeeRoot);
            Dictionary<string, string> have = GameSettingsIni.Load(ini);
            var updates = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (string key in new[] { "hair_simulation_quality", "hair_gpu_memory_budget", "fur_display_quality", "deepsurface_quality",
                "tessellation", "pom_quality", "decal_quality", "water_lighting_quality" })
            {
                string v;
                if (!have.TryGetValue(key, out v) || v == "default") updates[key] = "low";
            }
            string lens;
            if (!have.TryGetValue("lens_flares_screen_res_div_exponent", out lens) || lens == "default")
                updates["lens_flares_screen_res_div_exponent"] = "2";
            if (updates.Count > 0) GameSettingsIni.Save(ini, updates);
            PopulateControls();
            LoadIniRows();
            RefreshReadiness();
            MessageBox.Show("40 FPS Preset applied.\n\n1080p, " + (_gpu.IsNvidia ? "DLSS" : "FSR") + " 0.50, 40 fps cap, frame generation off, ray tracing off, 1080p Monitor Mode on, 6 GB option on, lighter hair and surface detail.\n\nIt is used the next time you start the game. Some indoor places can look black with ray tracing off.",
                "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }

        private void LoadIniRows()
        {
            _loadingUi = true;
            try
            {
                Dictionary<string, string> map = GameSettingsIni.Load(GameSettingsIni.GetPath(_natezeeRoot));
                foreach (SettingRowPanel row in _iniRows)
                {
                    string v;
                    row.SetValue(map.TryGetValue(row.SettingKey, out v) ? v : "default");
                }
                string texVal;
                _qTex.SelectedValue = map.TryGetValue("texture_detail", out texVal) ? texVal : "full";
            }
            finally { _loadingUi = false; }
        }

        private void ResetAllIniDefaults()
        {
            var updates = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (SettingDef d in SettingsCatalog.MainGraphicsDefs.Concat(SettingsCatalog.AdvancedGraphicsDefs))
                updates[d.Key] = "default";
            GameSettingsIni.Save(GameSettingsIni.GetPath(_natezeeRoot), updates);
            LoadIniRows();
        }

        private void RestoreIniBackup()
        {
            string ini = GameSettingsIni.GetPath(_natezeeRoot), bak = ini + ".launcher.bak";
            if (!File.Exists(bak)) { MessageBox.Show("No backup exists yet.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Information); return; }
            File.Copy(bak, ini, true);
            LoadIniRows();
        }

        private bool HasDlssCore() { return File.Exists(Path.Combine(_natezeeRoot, @"bin\dlss\nvngx_dlss.dll")); }
        private bool HasDlssFg() { return File.Exists(Path.Combine(_natezeeRoot, @"bin\dlss\nvngx_dlssg.dll")); }
        private bool HasStreamline() { return File.Exists(Path.Combine(_natezeeRoot, @"bin\streamline\sl.interposer.dll")) && File.Exists(Path.Combine(_natezeeRoot, @"bin\streamline\sl.dlss_g.dll")); }
        private bool HasFsr()
        {
            return File.Exists(Path.Combine(_natezeeRoot, @"bin\fsr\amd_fidelityfx_loader_dx12.dll"))
                && File.Exists(Path.Combine(_natezeeRoot, @"bin\fsr\amd_fidelityfx_upscaler_dx12.dll"))
                && File.Exists(Path.Combine(_natezeeRoot, @"bin\fsr\amd_fidelityfx_framegeneration_dx12.dll"));
        }

        private string EffectiveFgBackend()
        {
            if (_cfg.FrameGen == "off") return "off";
            if (!string.Equals(_cfg.FrameGenerator, "Auto", StringComparison.OrdinalIgnoreCase))
            {
                // DLSS FG (NGX) only generates 1 frame on RTX 40 -> 3x needs MVFG.
                if (string.Equals(_cfg.FrameGenerator, "dlss", StringComparison.OrdinalIgnoreCase) && (_cfg.FrameGen != "2x" || !_gpu.IsNvidiaAdaOrNewer)) return "mvfg";
                if (string.Equals(_cfg.FrameGenerator, "fsr", StringComparison.OrdinalIgnoreCase) && _cfg.FrameGen != "2x") return "mvfg";
                return _cfg.FrameGenerator;
            }
            if (_gpu.IsNvidia)
            {
                if (_cfg.FrameGen == "2x") return _gpu.IsNvidiaAdaOrNewer ? "dlss" : "fsr";
                return "mvfg";
            }
            return "fsr";
        }

        private static bool HasHighPerfGpuPref(string natezeeExe)
        {
            try
            {
                using (RegistryKey k = Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\DirectX\UserGpuPreferences"))
                {
                    if (k == null) return false;
                    string v = k.GetValue(Path.GetFullPath(natezeeExe)) as string;
                    return !string.IsNullOrEmpty(v) && v.IndexOf("GpuPreference=2", StringComparison.OrdinalIgnoreCase) >= 0;
                }
            }
            catch { return false; }
        }

        private void RefreshReadiness()
        {
            var ms = NativeApi.GetMemoryStatus();
            double freeRamGb = ms.ullAvailPhys / (1024.0 * 1024.0 * 1024.0);
            _lblFactsBar.Text = string.Format("{0} ({1:F1} GB)  \u00B7  {2} Threads  \u00B7  {3}x{4} {5}Hz  \u00B7  {6:F1} GB RAM free  \u00B7  {7}",
                _gpu.Name.Replace("NVIDIA GeForce ", ""), _gpu.VramGB, _logicalCores, _nativeRes.Width, _nativeRes.Height, _nativeHz, freeRamGb, _natezeeRoot);

            if (_lblFgTileDesc != null) _lblFgTileDesc.Text = GetFgSummaryDesc();

            string natezeeExe = Path.Combine(_natezeeRoot, @"bin\natezee.exe");
            bool hasExe = File.Exists(natezeeExe);
            bool hasGame = !string.IsNullOrEmpty(_gameDir) && File.Exists(Path.Combine(_gameDir, "game_scarlett_master.exe"));
            bool hasDlss = HasDlssCore();
            bool hasDlssFg = HasDlssFg();
            bool hasStreamline = HasStreamline();
            bool hasFsr = HasFsr();
            bool hasGpuPref = HasHighPerfGpuPref(natezeeExe);

            if (_lblGameDirVal != null) _lblGameDirVal.Text = hasGame ? _gameDir : "Not set";
            if (_lblGpuPrefVal != null) _lblGpuPrefVal.Text = hasGpuPref ? "High-Perf (OK)" : "Default (Not set)";
            if (_lblUpscalerRuntimeState != null)
            {
                _lblUpscalerRuntimeState.Text = string.Format("DLSS {0} \u00B7 FSR {1}",
                    hasDlss ? (hasDlssFg ? "OK" : "No FG") : "Missing",
                    hasFsr ? "OK" : "Missing");
            }
            if (_lblNvHeapVal != null)
            {
                _lblNvHeapVal.Text = !_gpu.IsNvidia ? "N/A"
                    : (_nvShaderHeapMb.HasValue
                        ? (_nvShaderHeapMb.Value >= 1024 ? _nvShaderHeapMb.Value + " MiB (OK)" : _nvShaderHeapMb.Value + " MiB (Default)")
                        : "Checking...");
            }
            if (_lblSavesVal != null)
                _lblSavesVal.Text = HasAnyFile(Path.Combine(_natezeeRoot, @"data\7952987A\saves")) ? "Saves present" : "Empty";
            if (_lblCacheVal != null)
            {
                string pipeDir = Path.Combine(_natezeeRoot, @"cache\pipelines");
                int pCount = Directory.Exists(pipeDir) ? Directory.EnumerateFiles(pipeDir, "*.bin").Take(10).Count() : 0;
                _lblCacheVal.Text = pCount > 0 ? "Warm cache" : "Empty";
            }

            bool pfMissing, pfLowCommit;
            long pfTotalPhysMb, pfCommitLimitMb, pfSizeMb;
            string pfSummary, pfHeroMsg;
            QueryPagefileStatus(out pfMissing, out pfLowCommit, out pfTotalPhysMb, out pfCommitLimitMb, out pfSizeMb, out pfSummary, out pfHeroMsg);
            if (_lblPagefileVal != null) _lblPagefileVal.Text = pfSummary;

            string fgBack = EffectiveFgBackend();
            bool needDlss = string.Equals(_cfg.Upscaler, "dlss", StringComparison.OrdinalIgnoreCase) && !hasDlss;
            bool needFsr = (string.Equals(_cfg.Upscaler, "fsr", StringComparison.OrdinalIgnoreCase) || fgBack == "fsr") && !hasFsr;
            bool needFgDll = (fgBack == "dlss" && !hasDlssFg) || (fgBack == "mvfg" && (!hasDlssFg || !hasStreamline));
            bool needNvHeap = _gpu.IsNvidia && _nvShaderHeapMb.HasValue && _nvShaderHeapMb.Value < 1024;

            string missingGameFile = hasGame ? FirstMissingGameFile(_gameDir) : null;
            bool lowDisk = GetFreeDiskGb(_natezeeRoot) < 6;
            List<string> issueNames = new List<string>();
            if (!hasGame) issueNames.Add("Game Folder");
            if (missingGameFile != null) issueNames.Add("Game Files");
            if (needDlss || needFsr || needFgDll) issueNames.Add(needDlss ? "DLSS files" : (needFgDll ? "Frame Gen files" : "FSR files"));
            if (!hasGpuPref) issueNames.Add("High-Perf GPU");
            if (needNvHeap) issueNames.Add("NVIDIA Shader Heap");
            if (pfMissing || pfLowCommit) issueNames.Add("Windows Pagefile");
            if (lowDisk) issueNames.Add("Low Disk Space");
            int issues = issueNames.Count;

            if (_navSetup != null && _navSetup.BadgeCount != issues) { _navSetup.BadgeCount = issues; _navSetup.Invalidate(); }
            if (_lblSetupSummary != null)
                _lblSetupSummary.Text = issues == 0 ? "All recommended checks passed." : "Needs attention: " + string.Join(", ", issueNames) + ".";
            if (_btnFixAllSetup != null) _btnFixAllSetup.Enabled = issues > 0 && !_downloadingRuntimes;
            if (_lblReadinessPill != null)
            {
                _lblReadinessPill.Text = issues == 0 ? "\u25CF  Ready" : string.Format("\u25CF  Setup ({0})", issues);
                _lblReadinessPill.Tag = issues == 0 ? "status_ok" : "status_warn";
                _lblReadinessPill.ForeColor = issues == 0 ? _pal.Ok : _pal.Warn;
            }

            _missingAction = "";
            if (!hasGame) { _missingAction = "game"; _btnMissingFix.Text = "Select Game Folder"; }
            else if (needDlss) { _missingAction = "dlss"; _btnMissingFix.Text = "Download DLSS"; }
            else if (string.Equals(_cfg.Upscaler, "fsr", StringComparison.OrdinalIgnoreCase) && !hasFsr) { _missingAction = "fsr"; _btnMissingFix.Text = "Download FSR"; }
            else if (fgBack == "dlss" && !hasDlssFg) { _missingAction = "dlss_fg"; _btnMissingFix.Text = "Download DLSS FG"; }
            else if (fgBack == "mvfg" && (!hasDlssFg || !hasStreamline)) { _missingAction = "dlss_fg"; _btnMissingFix.Text = "Download Streamline"; }
            else if (fgBack == "fsr" && !hasFsr) { _missingAction = "fsr"; _btnMissingFix.Text = "Download FSR"; }
            else if (pfMissing) { _missingAction = "pagefile_missing"; _btnMissingFix.Text = "Fix Pagefile"; }
            else if (needNvHeap) { _missingAction = "nv_heap"; _btnMissingFix.Text = "Fix Shader Heap"; }
            else if (pfLowCommit) { _missingAction = "pagefile_low"; _btnMissingFix.Text = "Fix Pagefile"; }

            bool busy = _downloadingRuntimes || (_activeProc != null && !_activeProc.HasExited);
            if (_missingAction == "") _btnMissingFix.Text = "Change Folder";
            _btnMissingFix.Visible = !busy;
            _btnMissingFix.Invalidate();

            if (busy) return;
            if (!hasExe) _lblHeroStatus.Text = "Missing bin\\natezee.exe in " + _natezeeRoot;
            else if (_missingAction == "game") _lblHeroStatus.Text = "Select your GTA VI game folder to get started.";
            else if (missingGameFile != null) _lblHeroStatus.Text = "Game folder is incomplete: " + missingGameFile + " is missing.";
            else if (_missingAction == "dlss") _lblHeroStatus.Text = "Missing bin\\dlss\\nvngx_dlss.dll \u2014 click Download DLSS.";
            else if (_missingAction == "fsr") _lblHeroStatus.Text = "Missing bin\\fsr\\ DLLs \u2014 click Download FSR.";
            else if (_missingAction == "dlss_fg") _lblHeroStatus.Text = "Missing Frame Gen DLLs in bin\\ \u2014 click " + _btnMissingFix.Text + ".";
            else if (_missingAction == "pagefile_missing" || _missingAction == "pagefile_low") _lblHeroStatus.Text = pfHeroMsg;
            else if (_missingAction == "nv_heap") _lblHeroStatus.Text = "NVIDIA Shader Heap is 512 MiB (can cause 0x887A0005 crash) \u2014 click Fix Shader Heap.";
            else if (_pendingUpdate != null) _lblHeroStatus.Text = "Update available: Nate Zee " + _pendingUpdate.TagName + " \u2014 click Check Update in the sidebar.";
            else if (_importedSaveNotice != "") _lblHeroStatus.Text = _importedSaveNotice;
            else _lblHeroStatus.Text = "Game: " + _gameDir;
        }

        private void FixAllRecommendedSetup()
        {
            if (_downloadingRuntimes) return;
            string natezeeExe = Path.Combine(_natezeeRoot, @"bin\natezee.exe");
            bool hasGame = !string.IsNullOrEmpty(_gameDir) && File.Exists(Path.Combine(_gameDir, "game_scarlett_master.exe"));
            if (!hasGame) { BrowseGameFolder(); return; }
            if (File.Exists(natezeeExe) && !HasHighPerfGpuPref(natezeeExe)) EnsureHighPerfGpuSilent(natezeeExe);
            if (_gpu.IsNvidia && _nvShaderHeapMb.HasValue && _nvShaderHeapMb.Value < 1024) ApplyNvShaderHeap();
            bool pfMissing, pfLowCommit; long a, b, c; string d, eMsg;
            QueryPagefileStatus(out pfMissing, out pfLowCommit, out a, out b, out c, out d, out eMsg);
            if (pfMissing || pfLowCommit) ApplyPagefileFix();
            RefreshReadiness();
            if (_missingAction == "dlss" || _missingAction == "dlss_fg" || _missingAction == "fsr") HandleMissingFixClick();
        }

        private void HandleMissingFixClick()
        {
            if (_missingAction == "game" || _missingAction == "") { BrowseGameFolder(); return; }
            if (_missingAction == "dlss") { PromptAndDownloadDlss(); return; }
            if (_missingAction == "dlss_fg") { StartRuntimeDownload(!HasDlssCore(), true, false); return; }
            if (_missingAction == "fsr") { StartRuntimeDownload(false, false, true); return; }
            if (_missingAction == "nv_heap") { ApplyNvShaderHeap(); return; }
            if (_missingAction == "pagefile_missing" || _missingAction == "pagefile_low") { ApplyPagefileFix(); return; }
        }

        private void PromptAndDownloadDlss()
        {
            if (_downloadingRuntimes) return;
            bool needFg = !HasDlssFg() || !HasStreamline();
            if (!needFg) { StartRuntimeDownload(true, false, false); return; }
            DialogResult dr = MessageBox.Show(
                "Include NVIDIA DLSS Frame Generation (Streamline SDK 2.14.16)?\n\n" +
                "Yes = DLSS + Frame Generation (~319 MB total)\n" +
                "No = DLSS Upscaler only (~56 MB)",
                "Nate Zee — Download DLSS",
                MessageBoxButtons.YesNoCancel,
                MessageBoxIcon.Question);
            if (dr == DialogResult.Cancel) return;
            StartRuntimeDownload(true, dr == DialogResult.Yes, false);
        }

        private void ApplyOptimize6GbToggle(bool enabled)
        {
            _loadingUi = true;
            try
            {
                _cfg.Optimize6GbVram = enabled;
                if (enabled)
                {
                    _cfg.Console = "series-s";
                    _cfg.StreamBudget = "Auto";
                    _cfg.UpscalerScale = "0.50";
                }
                if (_qOpt6Gb != null) _qOpt6Gb.Checked = enabled;
                if (_tgOpt6Gb != null) _tgOpt6Gb.Checked = enabled;
                if (enabled && _segConsole != null) _segConsole.SelectedValue = _cfg.Console;
                if (enabled && _ddStreamBudget != null) _ddStreamBudget.SelectedValue = _cfg.StreamBudget;
                if (enabled && _qScale != null) _qScale.SelectedValue = _cfg.UpscalerScale;
                if (enabled && _ddScale != null) _ddScale.SelectedValue = _cfg.UpscalerScale;
            }
            finally { _loadingUi = false; }
            SaveConfigSilent();
        }

        private void SaveConfigSilent() { try { _cfg.Save(_configPath); } catch { } }

        // ====================================================================
        // Launch Engine (Silent Universal Best Practices Under the Hood)
        // ====================================================================
        // Files every complete copy of the game has beside its program.
        private static string FirstMissingGameFile(string dir)
        {
            foreach (string f in new[] { "common.rpf", "appdata0.rpf", "levels.rpf", @"data\ttdb\graphics\ttdb_graphics.ttpf" })
                if (!File.Exists(Path.Combine(dir, f))) return f;
            return null;
        }

        private bool HasCompiledShaders()
        {
            try
            {
                string dir = Path.Combine(_natezeeRoot, @"cache\pipelines");
                if (!File.Exists(Path.Combine(dir, "created-pipelines.bin"))) return false;
                foreach (string blobs in Directory.EnumerateDirectories(dir, "blobs-*"))
                {
                    FileInfo made = new FileInfo(Path.Combine(blobs, "warm-manifest-v1.bin"));
                    if (made.Exists && made.Length > 0) return true;
                    if (Directory.EnumerateDirectories(blobs).Take(16).Count() >= 16) return true;
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            return false;
        }

        // Asks about what would make a start fail or stutter badly. False: do not start.
        private bool ConfirmReadyToStart(bool precompile)
        {
            string missing = FirstMissingGameFile(_gameDir);
            if (missing != null && MessageBox.Show("The game folder looks incomplete. This file is missing:\n" + missing + "\n\nThe game will probably not start. Start anyway?",
                "Nate Zee", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return false;

            long freeGb = GetFreeDiskGb(_natezeeRoot);
            if (freeGb < (precompile ? 10 : 6) && MessageBox.Show("Only " + freeGb + " GB is free on " + Path.GetPathRoot(Path.GetFullPath(_natezeeRoot)) + "\n\nCompiled shaders and streaming need more. Free about 20 GB, or expect stutter and missing textures.\n\nStart anyway?",
                "Nate Zee", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return false;

            double freeRamGb = NativeApi.GetMemoryStatus().ullAvailPhys / (1024.0 * 1024.0 * 1024.0);
            if (freeRamGb < 3.0 && MessageBox.Show(string.Format(CultureInfo.InvariantCulture, "Only {0:F1} GB of memory is free. Close your browser and other apps first, or the game may freeze or crash.\n\nStart anyway?", freeRamGb),
                "Nate Zee", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return false;

            if (!precompile && !HasCompiledShaders())
            {
                DialogResult dr = MessageBox.Show("Shaders are not compiled yet, so the game would stutter badly.\n\nYes = Compile Shaders now (recommended, slow the first time)\nNo = Play anyway",
                    "Nate Zee", MessageBoxButtons.YesNoCancel, MessageBoxIcon.Question);
                if (dr == DialogResult.Yes) { LaunchGame(true); return false; }
                if (dr != DialogResult.No) return false;
            }
            return true;
        }

        private void LaunchGame(bool precompile)
        {
            if (_downloadingRuntimes || (_activeProc != null && !_activeProc.HasExited)) return;

            string natezeeExe = Path.Combine(_natezeeRoot, @"bin\natezee.exe");
            if (!File.Exists(natezeeExe)) { MessageBox.Show("bin\\natezee.exe not found in " + _natezeeRoot, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error); return; }
            string gameExe = string.IsNullOrEmpty(_gameDir) ? "" : Path.Combine(_gameDir, "game_scarlett_master.exe");
            if (!File.Exists(gameExe)) { BrowseGameFolder(); return; }

            RefreshReadiness();
            if (!precompile && (_missingAction == "dlss" || _missingAction == "fsr" || _missingAction == "dlss_fg"))
            {
                DialogResult dr = MessageBox.Show(
                    "Required " + (_missingAction == "fsr" ? "AMD FSR" : "NVIDIA DLSS") + " DLLs are missing in bin\\.\n" +
                    "Download official SHA-256 verified DLLs now?\n\n" +
                    "Yes = Download now\nNo = Launch anyway",
                    "Nate Zee",
                    MessageBoxButtons.YesNoCancel,
                    MessageBoxIcon.Warning);
                if (dr == DialogResult.Cancel) return;
                if (dr == DialogResult.Yes) { HandleMissingFixClick(); return; }
            }
            else if (!precompile && _missingAction == "nv_heap")
            {
                DialogResult dr = MessageBox.Show(
                    "NVIDIA Shader Heap is at the 512 MiB driver default, which can cause 0x887A0005 Device Lost crashes.\n" +
                    "Raise it for natezee.exe now (1 Admin UAC prompt)?\n\n" +
                    "Yes = Fix now\nNo = Launch anyway",
                    "Nate Zee — NVIDIA Shader Heap",
                    MessageBoxButtons.YesNoCancel,
                    MessageBoxIcon.Warning);
                if (dr == DialogResult.Cancel) return;
                if (dr == DialogResult.Yes) { ApplyNvShaderHeap(); }
            }
            else if (!precompile && (_missingAction == "pagefile_missing" || (_missingAction == "pagefile_low" && !_pagefilePrompted)))
            {
                bool isMissing = _missingAction == "pagefile_missing";
                _pagefilePrompted = true;
                var msCheck = NativeApi.GetMemoryStatus();
                long physMb = (long)(msCheck.ullTotalPhys >> 20);
                long commitMb = (long)(msCheck.ullTotalPageFile >> 20);
                if (isMissing || physMb <= 13312)
                {
                    DialogResult dr = MessageBox.Show(
                        (isMissing
                            ? "No Windows Paging File is active. GTA VI / Nate Zee needs virtual memory commit headroom and will crash or freeze without a pagefile.\n\n"
                            : string.Format("Your PC has {0:F1} GB RAM and a {1:F1} GB Windows commit limit. Low commit headroom (< 28 GB) can cause shader-compile stalls or OOM.\n\n", physMb / 1024.0, commitMb / 1024.0)) +
                        "Configure a 24–32 GB Windows Paging File now (1 Admin UAC prompt; restart required afterwards)?\n\n" +
                        "Yes = Fix Pagefile\nNo = Launch anyway",
                        "Nate Zee — Windows Paging File",
                        MessageBoxButtons.YesNoCancel,
                        MessageBoxIcon.Warning);
                    if (dr == DialogResult.Cancel) return;
                    if (dr == DialogResult.Yes) { ApplyPagefileFix(); }
                }
            }

            if (!ConfirmReadyToStart(precompile)) return;

            try
            {
                foreach (string sub in new[] { "cache", @"cache\pipelines", "data", "logs", "mods" })
                    Directory.CreateDirectory(Path.Combine(_natezeeRoot, sub));
            }
            catch (UnauthorizedAccessException)
            {
                MessageBox.Show("Nate Zee cannot write to its own folder:\n" + _natezeeRoot + "\n\nMove it to a normal folder, outside Program Files.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }

            // Ensure High-Perf GPU preference silently for natezee.exe (no Admin needed)
            EnsureHighPerfGpuSilent(natezeeExe);
            TrimDrawnPipelines();
            InvalidateWarmManifestIfShaderReplaceChanged();

            Dictionary<string, string> env = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            List<string> args = new List<string>();
            string res = (_cfg.Resolution == "Auto" || string.IsNullOrEmpty(_cfg.Resolution))
                ? string.Format("{0}x{1}", _nativeRes.Width, _nativeRes.Height) : _cfg.Resolution;

            env["NATEZEE_GAME_DIR"] = _gameDir;
            env["NATEZEE_CACHE_DIR"] = Path.Combine(_natezeeRoot, "cache");
            env["NATEZEE_DATA_DIR"] = Path.Combine(_natezeeRoot, "data");
            env["NATEZEE_DLSS_PATH"] = Path.Combine(_natezeeRoot, @"bin\dlss");
            env["NATEZEE_FSR_PATH"] = Path.Combine(_natezeeRoot, @"bin\fsr");
            string srDir = Path.Combine(_natezeeRoot, @"bin\shader-replace");
            if (Directory.Exists(srDir)) env["NATEZEE_SHADER_REPLACE"] = srDir;
            env["NATEZEE_RESOLUTION"] = res;

            long freeGb = GetFreeDiskGb(_natezeeRoot);
            int dstorageCap = freeGb >= 22 ? 12 : (freeGb >= 14 ? 6 : (freeGb >= 10 ? 4 : (freeGb >= 6 ? 2 : 0)));
            env["MIMALLOC_PURGE_DELAY"] = "10";
            env["NATEZEE_DSTORAGE_CACHE_GB"] = dstorageCap.ToString(CultureInfo.InvariantCulture);
            env["NATEZEE_DSTORAGE_WORKERS"] = Math.Max(2, Math.Min(4, _logicalCores / 3)).ToString(CultureInfo.InvariantCulture);
            env["NATEZEE_DSTORAGE_STAGING_MB"] = "32";
            env["NATEZEE_KEEP_WORLD_LOAD"] = "1";
            env["NATEZEE_XMA_PRIORITY"] = "2"; env["NATEZEE_AUDIO_LOCK"] = "1";
            env["NATEZEE_TITLE_WATCHDOG"] = "0";
            env["NATEZEE_SEND_AS_PREPARED"] = "0";
            env["NATEZEE_HOST_FLOAT"] = "1";
            env["NATEZEE_DRIVER_CACHE_QUIET"] = "1";
            env["NATEZEE_ASYNC_RESIDENT"] = "1";
            if (_cfg.Optimize6GbVram)
            {
                env["NATEZEE_TIER_A_TUNE"] = "1";
                env["NATEZEE_UI_HALF"] = "1";
                // Smaller sun shadow atlas and volumetric raymarch on 6 GB cards.
                env["NATEZEE_SUN_ATLAS"] = "1024"; env["NATEZEE_VOL_RAYMARCH_LOW"] = "1";
            }
            else
            {
                env["NATEZEE_UI_HALF"] = "0";
            }
            if (!_cfg.RayTracing) env["NATEZEE_RT"] = "off";
            if (_cfg.FgBoost) env["NATEZEE_FG_FENCE_CAP"] = "0";
            env["NATEZEE_EVEN_PACE"] = _cfg.EvenPace ? "1" : "0";
            if (_cfg.CrashRecorder) env["NATEZEE_D3D12_DRED"] = "1";
            if (_cfg.PerfRecorder) env["NATEZEE_CARD_TIMES"] = "1";
            if (_cfg.LightRt) env["NATEZEE_EXTREME_TUNE"] = "1";
            if (_cfg.SubmitAhead) env["NATEZEE_SUBMIT_AHEAD"] = "1";
            if (_cfg.StrictTiledAlias) env["NATEZEE_TILED_STRICT_ALIAS"] = "1";
            if (_cfg.HdrOutput) env["NATEZEE_HDR"] = "1";
            if (_cfg.NoTearing) env["NATEZEE_NO_TEARING"] = "1";
            if (_cfg.Trainer) env["NATEZEE_TRAINER"] = "1";

            int af;
            if (int.TryParse(_cfg.ForceAf, out af) && af > 0) env["NATEZEE_FORCE_AF"] = af.ToString(CultureInfo.InvariantCulture);

            env["NATEZEE_PROMPTS"] = _cfg.Prompts;
            if (!_cfg.DualSense) { env["NATEZEE_DUALSENSE"] = "0"; env["NATEZEE_DS_TRIGGERS"] = "0"; env["NATEZEE_DS_HAPTICS"] = "0"; }
            else { env["NATEZEE_DS_TRIGGERS"] = "1"; env["NATEZEE_DS_HAPTICS"] = "1"; }

            env["NATEZEE_DISPLAY_MODE"] = _cfg.DisplayMode;
            if (_cfg.DisplayMode == "borderless") env["NATEZEE_BORDERLESS_EXACT"] = "1";
            env["NATEZEE_UPSCALER"] = _cfg.Upscaler;
            env["NATEZEE_SHARPENING"] = _cfg.Sharpening == "off" ? "0" : _cfg.Sharpening;
            string effReflex = "off";
            if (_gpu.IsNvidia)
            {
                effReflex = string.Equals(_cfg.Reflex, "Auto", StringComparison.OrdinalIgnoreCase)
                    ? (_cfg.FrameGen != "off" ? "on" : "off")
                    : _cfg.Reflex;
            }
            env["NATEZEE_REFLEX"] = effReflex;
            if (_cfg.Upscaler == "dlss" && _cfg.DlssPreset != "Default") env["NATEZEE_DLSS_PRESET"] = _cfg.DlssPreset;
            if (_cfg.Upscaler != "off") env["NATEZEE_UPSCALER_SCALE"] = _cfg.UpscalerScale;

            env["NATEZEE_FRAME_RATE"] = string.Equals(_cfg.FpsCap, "Uncap", StringComparison.OrdinalIgnoreCase) ? "240" : _cfg.FpsCap;
            env["NATEZEE_FRAME_GENERATION"] = _cfg.FrameGen;
            if (_cfg.FrameGen != "off")
            {
                string fgBack = EffectiveFgBackend();
                env["NATEZEE_FRAME_GENERATOR"] = fgBack;
                env["NATEZEE_PRESENT_QUEUE"] = "1";
                if (_cfg.FrameGen != "2x" && fgBack != "mvfg") env["NATEZEE_MFG_UNLOCKER"] = "1";
            }
            else { env["NATEZEE_PRESENT_QUEUE"] = _gpu.IsNvidia ? "1" : "0"; }

            args.Add("run");
            args.Add("\"" + gameExe + "\"");
            args.Add("--console");
            args.Add(_cfg.Console);
            args.Add("--execute");

            int streamMb;
            if (_cfg.StreamBudget != "Auto" && int.TryParse(_cfg.StreamBudget, out streamMb) && streamMb > 0)
            { args.Add("--stream-budget"); args.Add(streamMb.ToString(CultureInfo.InvariantCulture)); }

            if (_cfg.SkipIntro) { args.Add("--"); args.Add("-skipToIIS"); }

            if (precompile)
            {
                env["NATEZEE_PRELOAD"] = "1";
                env["NATEZEE_CORES"] = "free";
                long ramGb = (long)(NativeApi.GetMemoryStatus().ullTotalPhys >> 30);
                int maxPreload = ramGb <= 12 ? 4 : (ramGb <= 16 ? 8 : 16);
                env["NATEZEE_PRELOAD_THREADS"] = Math.Max(2, Math.Min(maxPreload, _logicalCores - 2)).ToString(CultureInfo.InvariantCulture);
            }

            string argLine = string.Join(" ", args);
            string logDir = Path.Combine(_natezeeRoot, "logs");
            _activeLogPath = Path.Combine(logDir, "play.log");
            _activeArchivePath = Path.Combine(logDir, string.Format("play-{0}.log", DateTime.Now.ToString("yyyyMMdd-HHmmss")));

            bool useTemp60 = _cfg.Force60Hz && !precompile;
            if (_cfg.AfterLaunch == "close" && !precompile && !useTemp60 && !_cfg.Monitor1080p)
            {
                ProcessStartInfo dpsi = new ProcessStartInfo { FileName = "cmd.exe", Arguments = string.Format("/c \"\"{0}\" {1} > \"{2}\" 2>&1\"", natezeeExe, argLine, _activeLogPath), WorkingDirectory = _natezeeRoot, UseShellExecute = false, CreateNoWindow = true };
                ScrubAndSetEnv(dpsi, env);
                Process.Start(dpsi);
                Application.Exit();
                return;
            }

            _switchedTo60 = false;
            _switchedTo1080 = false;
            if (_cfg.Monitor1080p && !precompile)
            {
                Size cur = NativeApi.GetCurrentResolution();
                int cap, times;
                if (!int.TryParse(_cfg.FpsCap, out cap)) cap = 0;
                if (!int.TryParse((_cfg.FrameGen ?? "").TrimEnd('x'), out times)) times = 1;
                if ((cur.Width != 1920 || cur.Height != 1080) && NativeApi.SetTempMode(1920, 1080, cap * times)) _switchedTo1080 = true;
            }
            if (useTemp60)
            {
                _origHz = NativeApi.GetCurrentHz();
                if (_origHz > 65 && NativeApi.SetTempHz(60)) _switchedTo60 = true;
            }

            try
            {
                _txtConsole.Clear();
                _logWriter = new StreamWriter(_activeLogPath, false, new UTF8Encoding(false)) { AutoFlush = true };
                ProcessStartInfo psi = new ProcessStartInfo { FileName = natezeeExe, Arguments = argLine, WorkingDirectory = _natezeeRoot, UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
                ScrubAndSetEnv(psi, env);

                _activeKind = precompile ? "preload" : "play";
                _activeProc = new Process { StartInfo = psi, EnableRaisingEvents = true };
                _activeProc.OutputDataReceived += OnProcessOutput;
                _activeProc.ErrorDataReceived += OnProcessOutput;
                _activeProc.Exited += OnProcessExited;
                _activeProc.Start();
                _activeProc.BeginOutputReadLine();
                _activeProc.BeginErrorReadLine();

                SetRunningUiState(true, precompile);
                if (_cfg.AfterLaunch == "minimize" && !precompile) { WindowState = FormWindowState.Minimized; NativeApi.TrimWorkingSet(); }
            }
            catch (Exception ex)
            {
                RestoreDisplayIfSwitched(); CloseLogWriter();
                MessageBox.Show("Failed to launch:\n" + ex.Message, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private static void ScrubAndSetEnv(ProcessStartInfo psi, Dictionary<string, string> env)
        {
            List<string> rm = new List<string>();
            foreach (string k in psi.EnvironmentVariables.Keys)
                if (k.StartsWith("NATEZEE_", StringComparison.OrdinalIgnoreCase) || k.Equals("MIMALLOC_PURGE_DELAY", StringComparison.OrdinalIgnoreCase)) rm.Add(k);
            foreach (string k in rm) psi.EnvironmentVariables.Remove(k);
            foreach (var kv in env) psi.EnvironmentVariables[kv.Key] = kv.Value;
        }

        private static readonly Regex RxPreload = new Regex(@"(\d+)\s*/\s*(\d+)", RegexOptions.Compiled);

        private void OnProcessOutput(object sender, DataReceivedEventArgs e)
        {
            if (e.Data == null) return;
            string line = e.Data;
            lock (_logLock) { if (_logWriter != null) { try { _logWriter.WriteLine(line); } catch { } } }
            if (IsHandleCreated && !IsDisposed)
            {
                try
                {
                    BeginInvoke(new Action(() =>
                    {
                        if (_txtConsole.TextLength > 180000) _txtConsole.Text = _txtConsole.Text.Substring(_txtConsole.TextLength - 90000);
                        _txtConsole.AppendText(line + Environment.NewLine);
                        if (_activeKind == "preload")
                        {
                            Match m = RxPreload.Match(line);
                            if (m.Success)
                            {
                                int done, total;
                                if (int.TryParse(m.Groups[1].Value, out done) && int.TryParse(m.Groups[2].Value, out total) && total > 0)
                                {
                                    int pct = Math.Max(0, Math.Min(100, (int)((done * 100L) / total)));
                                    _progPreload.Value = pct;
                                    _lblPreloadStat.Text = string.Format("{0:N0} / {1:N0} ({2}%)", done, total, pct);
                                }
                            }
                        }
                    }));
                }
                catch { }
            }
        }

        private void OnProcessExited(object sender, EventArgs e)
        {
            int code = -1;
            try { if (_activeProc != null) code = _activeProc.ExitCode; } catch { }
            CloseLogWriter();
            try { if (File.Exists(_activeLogPath) && !string.IsNullOrEmpty(_activeArchivePath)) File.Copy(_activeLogPath, _activeArchivePath, true); } catch { }
            RestoreDisplayIfSwitched();
            if (IsHandleCreated && !IsDisposed)
            {
                try
                {
                    BeginInvoke(new Action(() =>
                    {
                        SetRunningUiState(false, false);
                        _lblHeroStatus.Text = code == 0 ? "" : string.Format("Exited with code {0} (see Logs)", code);
                        if (WindowState == FormWindowState.Minimized) WindowState = FormWindowState.Normal;
                        RefreshReadiness();
                    }));
                }
                catch { }
            }
        }

        private void SetRunningUiState(bool running, bool precompile)
        {
            _btnPlay.Enabled = !running;
            _btnPlay.Visible = !running;
            _btnPreload.Enabled = !running;
            _btnStop.Visible = running;
            if (running) _btnStop.BringToFront();
            _progPreload.Visible = running && precompile;
            _lblPreloadStat.Visible = running && precompile;
            if (running) { _progPreload.Value = 0; _lblHeroStatus.Text = precompile ? "Compiling shaders..." : "Running..."; }
        }

        private void StopActiveProcess() { try { if (_activeProc != null && !_activeProc.HasExited) _activeProc.Kill(); } catch { } }
        private void CloseLogWriter() { lock (_logLock) { if (_logWriter != null) { try { _logWriter.Flush(); _logWriter.Dispose(); } catch { } _logWriter = null; } } }
        private bool _switchedTo1080;
        private void RestoreDisplayIfSwitched()
        {
            if (_switchedTo1080) { _switchedTo1080 = false; _switchedTo60 = false; try { NativeApi.RestoreSavedMode(); } catch { } return; }
            RestoreHzIfSwitched();
        }
        private void RestoreHzIfSwitched() { if (!_switchedTo60) return; _switchedTo60 = false; try { if (_origHz > 0) NativeApi.SetTempHz((uint)_origHz); else NativeApi.RestoreDefaultHz(); } catch { } }

        private static void EnsureHighPerfGpuSilent(string natezeeExe)
        {
            try
            {
                using (RegistryKey k = Registry.CurrentUser.CreateSubKey(@"Software\Microsoft\DirectX\UserGpuPreferences"))
                    k.SetValue(Path.GetFullPath(natezeeExe), "GpuPreference=2;SwapEffectUpgradeEnable=1;", RegistryValueKind.String);
            }
            catch { }
        }

        private void ApplyWindowsHighPerfGpuPref()
        {
            EnsureHighPerfGpuSilent(Path.Combine(_natezeeRoot, @"bin\natezee.exe"));
            RefreshReadiness();
            MessageBox.Show("Windows High-Performance GPU preference applied for natezee.exe.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }

        private void StartNvHeapCheckAsync()
        {
            if (!_gpu.IsNvidia) return;
            Thread t = new Thread(() =>
            {
                int? mb = QueryNvShaderHeapSync();
                if (!IsHandleCreated || IsDisposed) return;
                try
                {
                    BeginInvoke(new Action(() =>
                    {
                        _nvShaderHeapMb = mb;
                        RefreshReadiness();
                    }));
                }
                catch { }
            }) { IsBackground = true };
            t.Start();
        }

        private int? QueryNvShaderHeapSync()
        {
            string natezeeExe = Path.Combine(_natezeeRoot, @"bin\natezee.exe");
            if (!_gpu.IsNvidia || !File.Exists(natezeeExe)) return null;
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = natezeeExe,
                    Arguments = "nv-profile",
                    WorkingDirectory = _natezeeRoot,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                using (Process p = Process.Start(psi))
                {
                    string stdout = p.StandardOutput.ReadToEnd();
                    p.WaitForExit(3000);
                    Match m = Regex.Match(stdout, @"shader heap\s+(\d+)\s+MiB", RegexOptions.IgnoreCase);
                    if (m.Success)
                    {
                        int parsed;
                        if (int.TryParse(m.Groups[1].Value, out parsed)) return parsed;
                    }
                    if (stdout.IndexOf("not set", StringComparison.OrdinalIgnoreCase) >= 0 || stdout.IndexOf("512 MiB", StringComparison.OrdinalIgnoreCase) >= 0)
                        return 512;
                }
            }
            catch { }
            return null;
        }

        private void ApplyNvShaderHeap()
        {
            if (!_gpu.IsNvidia) return;
            string natezeeExe = Path.Combine(_natezeeRoot, @"bin\natezee.exe");
            if (!File.Exists(natezeeExe)) { MessageBox.Show("bin\\natezee.exe not found.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error); return; }

            int targetMb = _gpu.IsHighVram ? 2048 : 1024;
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = natezeeExe,
                    Arguments = "nv-profile --mb " + targetMb.ToString(CultureInfo.InvariantCulture),
                    WorkingDirectory = _natezeeRoot,
                    UseShellExecute = true,
                    Verb = "runas",
                    WindowStyle = ProcessWindowStyle.Hidden
                };
                using (Process p = Process.Start(psi))
                {
                    if (p != null) p.WaitForExit(15000);
                }
            }
            catch (System.ComponentModel.Win32Exception ex)
            {
                if (ex.NativeErrorCode == 1223) return; // User cancelled UAC
                MessageBox.Show("Failed to set NVIDIA Shader Heap:\n" + ex.Message, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            catch (Exception ex)
            {
                MessageBox.Show("Failed to set NVIDIA Shader Heap:\n" + ex.Message, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }

            _nvShaderHeapMb = QueryNvShaderHeapSync();
            RefreshReadiness();
            if (_nvShaderHeapMb.HasValue && _nvShaderHeapMb.Value >= 1024)
                MessageBox.Show(string.Format("NVIDIA Shader Heap set to {0} MiB for natezee.exe.", _nvShaderHeapMb.Value), "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Information);
            else
                MessageBox.Show("NVIDIA Shader Heap was not updated. Please ensure you accepted the Administrator prompt.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }

        private static void QueryPagefileStatus(out bool missing, out bool lowCommit, out long totalPhysMb, out long commitLimitMb, out long pageFileMb, out string summary, out string heroMsg)
        {
            var ms = NativeApi.GetMemoryStatus();
            totalPhysMb = (long)(ms.ullTotalPhys >> 20);
            commitLimitMb = (long)(ms.ullTotalPageFile >> 20);
            pageFileMb = Math.Max(0L, commitLimitMb - totalPhysMb);

            bool hasExistingReg = false;
            try
            {
                using (RegistryKey k = Registry.LocalMachine.OpenSubKey(@"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management"))
                {
                    if (k != null)
                    {
                        string[] ex = k.GetValue("ExistingPageFiles") as string[];
                        if (ex != null && ex.Any(s => !string.IsNullOrWhiteSpace(s))) hasExistingReg = true;
                    }
                }
            }
            catch { hasExistingReg = pageFileMb >= 1024; }

            missing = !hasExistingReg || pageFileMb < 1024;
            lowCommit = !missing && ((totalPhysMb <= 17408 && commitLimitMb < 28672) || commitLimitMb < 24576);

            double pfGb = pageFileMb / 1024.0;
            double commitGb = commitLimitMb / 1024.0;
            if (missing)
            {
                summary = "Missing! (0 GB)";
                heroMsg = "No Windows Paging File detected (causes OOM crashes/stalls) — click Fix Pagefile.";
            }
            else if (lowCommit)
            {
                summary = string.Format(CultureInfo.InvariantCulture, "Low ({0:F0}G PF / {1:F0}G)", pfGb, commitGb);
                heroMsg = string.Format(CultureInfo.InvariantCulture, "Low Windows Pagefile / Commit Limit ({0:F0} GB) — click Fix Pagefile (24-32 GB recommended).", commitGb);
            }
            else
            {
                summary = string.Format(CultureInfo.InvariantCulture, "{0:F0}G PF / {1:F0}G OK", pfGb, commitGb);
                heroMsg = "";
            }
        }

        private void ApplyPagefileFix()
        {
            DriveInfo bestDrive = null;
            try
            {
                string natezeeDriveRoot = Path.GetPathRoot(_natezeeRoot) ?? "";
                var fixedDrives = DriveInfo.GetDrives().Where(d => d.DriveType == DriveType.Fixed && d.IsReady).ToList();
                bestDrive = fixedDrives.FirstOrDefault(d => string.Equals(d.Name, natezeeDriveRoot, StringComparison.OrdinalIgnoreCase) && d.AvailableFreeSpace >= 38L * 1024 * 1024 * 1024)
                    ?? fixedDrives.OrderByDescending(d => d.AvailableFreeSpace).FirstOrDefault();
            }
            catch { }

            if (bestDrive == null)
            {
                MessageBox.Show("Could not detect a ready local drive for pagefile.sys.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }

            long freeGb = bestDrive.AvailableFreeSpace / (1024L * 1024L * 1024L);
            int initMb = freeGb >= 40 ? 24576 : (freeGb >= 28 ? 16384 : 0);
            int maxMb  = freeGb >= 40 ? 32768 : (freeGb >= 28 ? 24576 : 0);
            if (initMb == 0)
            {
                MessageBox.Show(string.Format("Drive {0} only has {1} GB free (at least 28 GB free is recommended for a 16-24 GB pagefile).", bestDrive.Name, freeGb),
                    "Nate Zee — Windows Paging File", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            string pfPath = bestDrive.Name.TrimEnd('\\') + "\\pagefile.sys";
            DialogResult confirm = MessageBox.Show(
                string.Format("Configure Windows Paging File on {0} ({1}–{2} MB; {3} GB free)?\n\nRequires 1 Administrator UAC prompt and a Windows restart afterwards to take effect.",
                    pfPath, initMb, maxMb, freeGb),
                "Nate Zee — Fix Windows Paging File",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Question);
            if (confirm != DialogResult.Yes) return;

            string psScript = string.Format(CultureInfo.InvariantCulture,
                "$ErrorActionPreference='Stop'; " +
                "$cs=Get-CimInstance Win32_ComputerSystem; " +
                "if($cs.AutomaticManagedPagefile){{ Set-CimInstance -InputObject $cs -Property @{{AutomaticManagedPagefile=$false}} }}; " +
                "Get-CimInstance Win32_PageFileSetting -ErrorAction SilentlyContinue | Remove-CimInstance -ErrorAction SilentlyContinue; " +
                "New-CimInstance -ClassName Win32_PageFileSetting -Property @{{Name='{0}';InitialSize={1};MaximumSize={2}}} | Out-Null",
                pfPath.Replace("'", "''"), initMb, maxMb);
            string encoded = Convert.ToBase64String(Encoding.Unicode.GetBytes(psScript));

            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = "powershell.exe",
                    Arguments = "-NoProfile -ExecutionPolicy Bypass -EncodedCommand " + encoded,
                    UseShellExecute = true,
                    Verb = "runas",
                    WindowStyle = ProcessWindowStyle.Hidden
                };
                using (Process p = Process.Start(psi))
                {
                    if (p != null) p.WaitForExit(20000);
                    if (p == null || p.ExitCode != 0)
                    {
                        MessageBox.Show("Windows Paging File update did not complete (exit code " + (p != null ? p.ExitCode.ToString(CultureInfo.InvariantCulture) : "?") + ").",
                            "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                        return;
                    }
                }
            }
            catch (System.ComponentModel.Win32Exception ex)
            {
                if (ex.NativeErrorCode == 1223) return;
                MessageBox.Show("Failed to configure Windows Paging File:\n" + ex.Message, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            catch (Exception ex)
            {
                MessageBox.Show("Failed to configure Windows Paging File:\n" + ex.Message, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }

            RefreshReadiness();
            MessageBox.Show(string.Format("Windows Paging File configured ({0}: {1}–{2} MB).\nPlease restart Windows so the new virtual memory commit limit becomes active.", pfPath, initMb, maxMb),
                "Nate Zee — Restart Recommended", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }

        private void TrimDrawnPipelines()
        {
            string f = Path.Combine(_natezeeRoot, @"cache\pipelines\drawn-pipelines.txt");
            if (!File.Exists(f)) return;
            try
            {
                string[] raw = File.ReadAllLines(f, Encoding.UTF8).Select(l => l.Trim()).Where(l => l.Length > 0).ToArray();
                if (raw.Length <= 8192) return;
                HashSet<string> seen = new HashSet<string>(StringComparer.Ordinal);
                List<string> kept = new List<string>(8192);
                int head = Math.Min(2048, raw.Length);
                for (int i = 0; i < head; i++) if (seen.Add(raw[i])) kept.Add(raw[i]);
                List<string> tail = new List<string>();
                for (int i = raw.Length - 1; i >= head && (kept.Count + tail.Count) < 8192; i--) if (seen.Add(raw[i])) tail.Add(raw[i]);
                tail.Reverse(); kept.AddRange(tail);
                File.WriteAllLines(f, kept, new UTF8Encoding(false));
            }
            catch { }
        }

        private string ComputeShaderReplaceStamp()
        {
            string srDir = Path.Combine(_natezeeRoot, @"bin\shader-replace");
            if (!Directory.Exists(srDir)) return "none";
            try
            {
                string[] files = Directory.GetFiles(srDir)
                    .Where(f => f.EndsWith(".dxil", StringComparison.OrdinalIgnoreCase)
                        || f.EndsWith(".views", StringComparison.OrdinalIgnoreCase)
                        || f.EndsWith(".interface", StringComparison.OrdinalIgnoreCase))
                    .ToArray();
                Array.Sort(files, StringComparer.OrdinalIgnoreCase);
                StringBuilder sb = new StringBuilder();
                foreach (string f in files)
                {
                    FileInfo fi = new FileInfo(f);
                    sb.Append(fi.Name).Append('|').Append(fi.Length).Append('|').Append(fi.LastWriteTimeUtc.Ticks).Append(';');
                }
                using (SHA256 sha = SHA256.Create())
                {
                    byte[] hash = sha.ComputeHash(Encoding.UTF8.GetBytes(sb.ToString()));
                    return files.Length.ToString(CultureInfo.InvariantCulture) + ":" + BitConverter.ToString(hash).Replace("-", "");
                }
            }
            catch { return "err"; }
        }

        private void InvalidateWarmManifestIfShaderReplaceChanged()
        {
            string cacheDir = Path.Combine(_natezeeRoot, "cache");
            string stampPath = Path.Combine(cacheDir, "shader-replace.stamp");
            string current = ComputeShaderReplaceStamp();
            try
            {
                if (!File.Exists(stampPath))
                {
                    File.WriteAllText(stampPath, current, new UTF8Encoding(false));
                    return;
                }
                string prev = File.ReadAllText(stampPath, Encoding.UTF8).Trim();
                if (!string.Equals(prev, current, StringComparison.Ordinal))
                {
                    AppUpdater.DeleteWarmManifests(_natezeeRoot);
                    File.WriteAllText(stampPath, current, new UTF8Encoding(false));
                }
            }
            catch { }
        }

        private static long DeleteDirSafe(string dir)
        {
            if (!Directory.Exists(dir)) return 0;
            long freed = 0;
            try
            {
                foreach (string f in Directory.GetFiles(dir, "*", SearchOption.AllDirectories))
                {
                    try { freed += new FileInfo(f).Length; } catch { }
                }
                Directory.Delete(dir, true);
            }
            catch { }
            return freed;
        }

        private void ClearCompiledShaderCache()
        {
            if ((_activeProc != null && !_activeProc.HasExited) || AppUpdater.IsGameRunning())
            {
                MessageBox.Show("Please close the game before clearing the shader cache.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            DialogResult dr = MessageBox.Show(
                "Clear compiled shader cache & driver pipeline blobs?\n\n" +
                "Deletes: cache\\shaders\\ and blobs-windows-* (warm-manifest).\n" +
                "Preserves: saves (data\\), settings.ini, DirectStorage cache, and pipeline list.\n\n" +
                "Run 'Compile Shaders' once after clearing for smooth gameplay.",
                "Nate Zee — Clear Shader Cache",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Question);
            if (dr != DialogResult.Yes) return;

            long freedBytes = 0;
            string cacheDir = Path.Combine(_natezeeRoot, "cache");
            string shadersDir = Path.Combine(cacheDir, "shaders");
            freedBytes += DeleteDirSafe(shadersDir);
            Directory.CreateDirectory(shadersDir);

            foreach (string parent in new[] { cacheDir, Path.Combine(cacheDir, "pipelines") })
            {
                if (!Directory.Exists(parent)) continue;
                try
                {
                    foreach (string blobDir in Directory.GetDirectories(parent, "blobs-windows-*"))
                        freedBytes += DeleteDirSafe(blobDir);
                }
                catch { }
            }
            try
            {
                string stampPath = Path.Combine(cacheDir, "shader-replace.stamp");
                if (File.Exists(stampPath)) File.Delete(stampPath);
            }
            catch { }

            double mb = freedBytes / (1024.0 * 1024.0);
            string sizeStr = mb >= 1024.0 ? string.Format("{0:F2} GB", mb / 1024.0) : string.Format("{0:F1} MB", mb);
            MessageBox.Show(
                string.Format("Cleared {0} of compiled shader & pipeline cache.\nClick 'Compile Shaders' before pressing PLAY.", sizeStr),
                "Nate Zee",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
        }

        private static long GetFreeDiskGb(string path)
        {
            try { return new DriveInfo(Path.GetPathRoot(Path.GetFullPath(path))).AvailableFreeSpace / (1024L * 1024L * 1024L); }
            catch { return 0; }
        }

        // The folder that holds the game's program: the one given, or one inside it.
        private static string FindGameFolder(string dir, int depth)
        {
            if (File.Exists(Path.Combine(dir, "game_scarlett_master.exe"))) return dir;
            if (depth == 0) return null;
            try
            {
                foreach (string sub in Directory.GetDirectories(dir))
                {
                    string found = FindGameFolder(sub, depth - 1);
                    if (found != null) return found;
                }
            }
            catch (UnauthorizedAccessException) { }
            catch (IOException) { }
            return null;
        }

        private void BrowseGameFolder()
        {
            using (FolderBrowserDialog fbd = new FolderBrowserDialog { Description = "Select folder containing game_scarlett_master.exe" })
            {
                if (!string.IsNullOrEmpty(_gameDir) && Directory.Exists(_gameDir)) fbd.SelectedPath = _gameDir;
                if (fbd.ShowDialog() == DialogResult.OK)
                {
                    string picked = FindGameFolder(fbd.SelectedPath.TrimEnd('\\'), 2);
                    if (picked == null)
                    { MessageBox.Show("game_scarlett_master.exe was not found in that folder or the folders inside it.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Warning); return; }
                    _gameDir = picked;
                    if (_lblGameDirVal != null) _lblGameDirVal.Text = _gameDir;
                    try { File.WriteAllText(Path.Combine(_natezeeRoot, "game-dir.txt"), _gameDir + Environment.NewLine, new UTF8Encoding(false)); }
                    catch (Exception ex) { MessageBox.Show("Could not save the game folder. Move Nate Zee to a folder you can write to, outside Program Files.\n\n" + ex.Message, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Warning); }
                    RefreshReadiness();
                }
            }
        }

        private static bool HasAnyFile(string dir)
        {
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return false;
            try { return Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories).Any(); }
            catch { return false; }
        }

        private static void CopyDirectory(string srcDir, string dstDir)
        {
            Directory.CreateDirectory(dstDir);
            foreach (string file in Directory.GetFiles(srcDir))
                File.Copy(file, Path.Combine(dstDir, Path.GetFileName(file)), true);
            foreach (string sub in Directory.GetDirectories(srcDir))
                CopyDirectory(sub, Path.Combine(dstDir, Path.GetFileName(sub)));
        }

        private static string ResolveSavesFolder(string picked)
        {
            string[] candidates = new[]
            {
                Path.Combine(picked, @"data\7952987A\saves"),
                Path.Combine(picked, @"7952987A\saves"),
                Path.Combine(picked, "saves"),
                picked
            };
            foreach (string c in candidates)
            {
                if (HasAnyFile(c))
                {
                    // Guard against accidentally picking an unrelated root folder: must look like saves folder
                    if (c.Equals(picked, StringComparison.OrdinalIgnoreCase))
                    {
                        string leaf = Path.GetFileName(c.TrimEnd('\\')) ?? "";
                        if (!leaf.Equals("saves", StringComparison.OrdinalIgnoreCase) && !Directory.Exists(Path.Combine(c, "0009000000000001")))
                            continue;
                    }
                    return c;
                }
            }
            return null;
        }

        private void TryAutoImportAppDataSaves()
        {
            try
            {
                string localSaves = Path.Combine(_natezeeRoot, @"data\7952987A\saves");
                if (HasAnyFile(localSaves)) return;
                string appData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                if (string.IsNullOrEmpty(appData)) return;
                string srcSaves = Path.Combine(appData, @"natezee\data\7952987A\saves");
                if (!HasAnyFile(srcSaves)) return;
                if (string.Equals(Path.GetFullPath(srcSaves).TrimEnd('\\'), Path.GetFullPath(localSaves).TrimEnd('\\'), StringComparison.OrdinalIgnoreCase)) return;
                CopyDirectory(srcSaves, localSaves);
                _importedSaveNotice = "Existing saves imported automatically from %LOCALAPPDATA%\\natezee\\data.";
            }
            catch { }
        }

        private void ImportSavesFromFolder()
        {
            using (FolderBrowserDialog fbd = new FolderBrowserDialog { Description = "Select an existing data or saves folder" })
            {
                if (fbd.ShowDialog() != DialogResult.OK) return;
                string picked = fbd.SelectedPath.TrimEnd('\\');
                string srcSaves = ResolveSavesFolder(picked);
                if (string.IsNullOrEmpty(srcSaves))
                {
                    MessageBox.Show("No valid save files (7952987A\\saves) were found in that folder.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                string localSaves = Path.Combine(_natezeeRoot, @"data\7952987A\saves");
                if (string.Equals(Path.GetFullPath(srcSaves).TrimEnd('\\'), Path.GetFullPath(localSaves).TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
                {
                    MessageBox.Show("That is already Nate Zee's active saves folder.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Information);
                    return;
                }
                try
                {
                    string backupNote = "";
                    if (HasAnyFile(localSaves))
                    {
                        string bak = Path.Combine(_natezeeRoot, @"data\7952987A\saves.before-import-" + DateTime.Now.ToString("yyyyMMdd-HHmmss") + ".bak");
                        CopyDirectory(localSaves, bak);
                        backupNote = "\nPrevious saves backed up to:\n" + bak;
                    }
                    CopyDirectory(srcSaves, localSaves);
                    RefreshReadiness();
                    MessageBox.Show("Saves imported successfully from:\n" + srcSaves + backupNote, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Information);
                }
                catch (Exception ex)
                {
                    MessageBox.Show("Failed to import saves:\n" + ex.Message, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
            }
        }

        private void OpenControlsIni()
        {
            string p = Path.Combine(_natezeeRoot, "controls.ini");
            if (!File.Exists(p)) { string ex = Path.Combine(_natezeeRoot, "controls.example.ini"); if (File.Exists(ex)) File.Copy(ex, p); }
            if (File.Exists(p)) Process.Start("notepad.exe", "\"" + p + "\"");
        }

        private static void OpenFolder(string dir) { if (!Directory.Exists(dir)) Directory.CreateDirectory(dir); Process.Start("explorer.exe", "\"" + dir + "\""); }

        // ====================================================================
        // Official Upscaler Runtime Downloader (SHA-256 Verified)
        // ====================================================================
        private void SetDownloadUiState(bool active, string statusText)
        {
            _downloadingRuntimes = active;
            _btnPlay.Enabled = !active;
            _btnPreload.Enabled = !active;
            if (_btnDlDlss != null) _btnDlDlss.Enabled = !active;
            if (_btnDlFsr != null) _btnDlFsr.Enabled = !active;
            if (_btnFixAllSetup != null && active) _btnFixAllSetup.Enabled = false;
            if (_btnCheckUpdate != null) _btnCheckUpdate.Enabled = !active;
            if (_btnAdvCheckUpdate != null) _btnAdvCheckUpdate.Enabled = !active;
            _progPreload.Visible = active;
            _lblPreloadStat.Visible = active;
            if (active)
            {
                _btnMissingFix.Visible = false;
                _progPreload.Value = 0;
                _lblPreloadStat.Text = "0%";
                _lblHeroStatus.Text = statusText;
                SwitchPage("Play");
            }
            else
            {
                RefreshReadiness();
            }
        }

        private void OnCheckUpdateClicked()
        {
            if (_downloadingRuntimes || _checkingUpdates) return;
            if (_activeProc != null && !_activeProc.HasExited)
            {
                MessageBox.Show("Please close the running game before checking/installing updates.", "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            if (_pendingUpdate != null && AppUpdater.IsNewer(_pendingUpdate.TagName, AppVersion))
            {
                PromptAndInstallUpdate(_pendingUpdate);
                return;
            }
            CheckForUpdatesAsync(true);
        }

        private void CheckForUpdatesAsync(bool interactive)
        {
            if (_checkingUpdates || _downloadingRuntimes) return;
            _checkingUpdates = true;
            if (_btnCheckUpdate != null) _btnCheckUpdate.Text = "Checking...";
            if (_btnAdvCheckUpdate != null) _btnAdvCheckUpdate.Text = "Checking...";
            if (_lblAdvUpdateVal != null) _lblAdvUpdateVal.Text = "Checking...";

            Thread t = new Thread(() =>
            {
                AppUpdater.ReleaseInfo rel = null;
                string err = null;
                try { rel = AppUpdater.FetchLatestRelease(AppVersion); }
                catch (Exception ex) { err = ex.Message; }

                if (!IsHandleCreated || IsDisposed) return;
                try
                {
                    BeginInvoke(new Action(() =>
                    {
                        _checkingUpdates = false;
                        if (err != null)
                        {
                            UpdateCheckUiLabels(null);
                            if (interactive)
                            {
                                DialogResult dr = MessageBox.Show(
                                    "Could not check GitHub releases:\n" + err + "\n\nOpen the GitHub Releases page in your browser?",
                                    "Nate Zee — Check Update",
                                    MessageBoxButtons.YesNo,
                                    MessageBoxIcon.Warning);
                                if (dr == DialogResult.Yes) AppUpdater.OpenReleasesPage();
                            }
                            return;
                        }

                        bool newer = rel != null && AppUpdater.IsNewer(rel.TagName, AppVersion);
                        _pendingUpdate = newer ? rel : null;
                        UpdateCheckUiLabels(rel);
                        RefreshReadiness();

                        if (interactive)
                        {
                            if (newer)
                            {
                                PromptAndInstallUpdate(rel);
                            }
                            else
                            {
                                string latestLabel = rel != null && !string.IsNullOrEmpty(rel.TagName) ? rel.TagName : ("v" + AppVersion);
                                MessageBox.Show(
                                    string.Format("You are up to date.\n\nInstalled: v{0}\nLatest GitHub Release: {1}", AppVersion, latestLabel),
                                    "Nate Zee — Up to Date",
                                    MessageBoxButtons.OK,
                                    MessageBoxIcon.Information);
                            }
                        }
                    }));
                }
                catch { _checkingUpdates = false; }
            }) { IsBackground = true };
            t.Start();
        }

        private void UpdateCheckUiLabels(AppUpdater.ReleaseInfo rel)
        {
            bool newer = _pendingUpdate != null && AppUpdater.IsNewer(_pendingUpdate.TagName, AppVersion);
            if (_btnCheckUpdate != null)
            {
                _btnCheckUpdate.Text = newer ? ("Update: " + _pendingUpdate.TagName) : "Check Update";
                _btnCheckUpdate.Primary = newer;
                _btnCheckUpdate.Invalidate();
            }
            if (_btnAdvCheckUpdate != null)
            {
                _btnAdvCheckUpdate.Text = newer ? "Update Now" : "Check Update";
                _btnAdvCheckUpdate.Primary = newer;
                _btnAdvCheckUpdate.Invalidate();
            }
            if (_lblAdvUpdateVal != null)
            {
                if (newer) _lblAdvUpdateVal.Text = "New: " + _pendingUpdate.TagName;
                else if (rel != null && !string.IsNullOrEmpty(rel.TagName)) _lblAdvUpdateVal.Text = "Up to date (" + rel.TagName + ")";
                else _lblAdvUpdateVal.Text = "v" + AppVersion;
            }
        }

        private void PromptAndInstallUpdate(AppUpdater.ReleaseInfo rel)
        {
            if (rel == null || _downloadingRuntimes) return;
            string notes = AppUpdater.SummarizeNotes(rel.Body, 450);
            string sizeInfo = rel.ZipSize > 0
                ? string.Format(CultureInfo.InvariantCulture, " ({0:F1} MB)", rel.ZipSize / 1048576.0)
                : "";
            bool hasZip = !string.IsNullOrEmpty(rel.ZipUrl);

            if (!hasZip)
            {
                DialogResult openDr = MessageBox.Show(
                    string.Format("Nate Zee {0} is available (installed: v{1}).\n\n{2}\n\nOpen the GitHub release page to download?",
                        rel.TagName, AppVersion, notes),
                    "Nate Zee — Update Available",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Information);
                if (openDr == DialogResult.Yes) AppUpdater.OpenReleaseUrl(rel.HtmlUrl);
                return;
            }

            DialogResult dr = MessageBox.Show(
                string.Format(
                    "Nate Zee {0}{1} is available (installed: v{2}).\n\n{3}\n\n" +
                    "Yes = Download, SHA-256 verify & auto-update now (saves & settings preserved)\n" +
                    "No = Open GitHub release page in browser",
                    rel.TagName, sizeInfo, AppVersion, notes),
                "Nate Zee — Update Available",
                MessageBoxButtons.YesNoCancel,
                MessageBoxIcon.Question);

            if (dr == DialogResult.No) { AppUpdater.OpenReleaseUrl(rel.HtmlUrl); return; }
            if (dr != DialogResult.Yes) return;

            StartAppUpdateDownload(rel);
        }

        private void StartAppUpdateDownload(AppUpdater.ReleaseInfo rel)
        {
            if (_downloadingRuntimes || (_activeProc != null && !_activeProc.HasExited)) return;
            SetDownloadUiState(true, "Downloading Nate Zee " + rel.TagName + "...");
            Thread t = new Thread(() =>
            {
                string err = null;
                AppUpdater.StagedUpdate staged = null;
                try
                {
                    Action<int, string> report = (pct, msg) =>
                    {
                        if (!IsHandleCreated || IsDisposed) return;
                        try
                        {
                            BeginInvoke(new Action(() =>
                            {
                                int clamped = Math.Max(0, Math.Min(100, pct));
                                _progPreload.Value = clamped;
                                _lblPreloadStat.Text = clamped + "%";
                                _lblHeroStatus.Text = msg;
                            }));
                        }
                        catch { }
                    };
                    staged = AppUpdater.DownloadAndStage(_natezeeRoot, rel, report);
                }
                catch (Exception ex) { err = ex.Message; }

                if (!IsHandleCreated || IsDisposed) return;
                try
                {
                    BeginInvoke(new Action(() =>
                    {
                        if (err != null)
                        {
                            SetDownloadUiState(false, "");
                            MessageBox.Show("Update failed:\n" + err, "Nate Zee — Update", MessageBoxButtons.OK, MessageBoxIcon.Error);
                            return;
                        }
                        _lblHeroStatus.Text = "Restarting Nate Zee to finish update...";
                        try
                        {
                            AppUpdater.LaunchSwapperAndRestart(staged);
                            Application.Exit();
                        }
                        catch (Exception ex)
                        {
                            SetDownloadUiState(false, "");
                            MessageBox.Show("Update files were prepared, but launcher restart failed:\n" + ex.Message, "Nate Zee — Update", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                        }
                    }));
                }
                catch { }
            }) { IsBackground = true };
            t.Start();
        }

        private void StartRuntimeDownload(bool dlssCore, bool dlssFg, bool fsr)
        {
            if (_downloadingRuntimes || (_activeProc != null && !_activeProc.HasExited)) return;
            SetDownloadUiState(true, "Preparing download...");
            Thread t = new Thread(() =>
            {
                string err = null;
                int installed = 0;
                try
                {
                    Action<int, string> report = (pct, msg) =>
                    {
                        if (!IsHandleCreated || IsDisposed) return;
                        try
                        {
                            BeginInvoke(new Action(() =>
                            {
                                int clamped = Math.Max(0, Math.Min(100, pct));
                                _progPreload.Value = clamped;
                                _lblPreloadStat.Text = clamped + "%";
                                _lblHeroStatus.Text = msg;
                            }));
                        }
                        catch { }
                    };
                    installed = RuntimeDownloader.Install(_natezeeRoot, dlssCore, dlssFg, fsr, report);
                }
                catch (Exception ex) { err = ex.Message; }

                if (!IsHandleCreated || IsDisposed) return;
                try
                {
                    BeginInvoke(new Action(() =>
                    {
                        SetDownloadUiState(false, "");
                        if (err != null)
                        {
                            MessageBox.Show("Download failed:\n" + err, "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Error);
                        }
                        else
                        {
                            _lblHeroStatus.Text = installed > 0
                                ? string.Format("Installed and verified {0} upscaler file(s).", installed)
                                : "All selected upscaler DLLs are already verified.";
                            MessageBox.Show(
                                installed > 0
                                    ? string.Format("Downloaded and SHA-256 verified {0} file(s) into bin\\.", installed)
                                    : "All selected upscaler DLLs are already present and SHA-256 verified.",
                                "Nate Zee", MessageBoxButtons.OK, MessageBoxIcon.Information);
                        }
                    }));
                }
                catch { }
            }) { IsBackground = true };
            t.Start();
        }
    }

    static class RuntimeDownloader
    {
        private class FileItem
        {
            public string Url, SubDir, FileName, Sha256;
            public FileItem(string url, string subDir, string fileName, string sha256)
            {
                Url = url; SubDir = subDir; FileName = fileName; Sha256 = sha256;
            }
        }

        private class ZipExtractItem
        {
            public string EntryPath, SubDir, FileName, Sha256;
            public ZipExtractItem(string entryPath, string subDir, string fileName, string sha256)
            {
                EntryPath = entryPath; SubDir = subDir; FileName = fileName; Sha256 = sha256;
            }
        }

        private const string DlssBase = "https://github.com/NVIDIA/DLSS/raw/9981c6350dc58c0ce21f024fd65e31e851c31689";
        private const string FsrBase = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/raw/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX";
        private const string StreamlineUrl = "https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip";
        private const string StreamlineZipSha = "32041E51DB0CAB709A271B72A352281B690C2ABBD669A827809401A5DD23956B";

        private static readonly FileItem[] DlssItems = new[]
        {
            new FileItem(DlssBase + "/lib/Windows_x86_64/rel/nvngx_dlss.dll", @"bin\dlss", "nvngx_dlss.dll", "D00B5B0AB29C3CA101B70C3A5ECB3A01B7EF33766A3383A28A18623083E6123E"),
            new FileItem(DlssBase + "/LICENSE.txt", @"bin\dlss", "LICENSE.txt", "D4216E39EBEF5F9B50A6712EBB37BEEB5379862A67733A9999C651F21592AAF0")
        };

        private static readonly FileItem[] FsrItems = new[]
        {
            new FileItem(FsrBase + "/signedbin/amd_fidelityfx_loader_dx12.dll", @"bin\fsr", "amd_fidelityfx_loader_dx12.dll", "E2191D3C0828BE45EB8AFFD4E3EC0378F2293ADC345B772A7170EDCF3B021ECB"),
            new FileItem(FsrBase + "/signedbin/amd_fidelityfx_upscaler_dx12.dll", @"bin\fsr", "amd_fidelityfx_upscaler_dx12.dll", "AAD4FCCCCB29084A655F9A4F9F613BD22C8C03FB4A0F8840148CC6543B4CCACE"),
            new FileItem(FsrBase + "/signedbin/amd_fidelityfx_framegeneration_dx12.dll", @"bin\fsr", "amd_fidelityfx_framegeneration_dx12.dll", "E6843252F58B0341A0D80F6A20BC0D840643EE95BC48C22CAC08745344577BB6"),
            new FileItem(FsrBase + "/docs/license.md", @"bin\fsr", "LICENSE.md", "32357259B965D6A8001E9E508BA60EDA6034027C5923A7D226FFBAFF813C2BFB")
        };

        private static readonly ZipExtractItem[] StreamlineItems = new[]
        {
            new ZipExtractItem("bin/x64/nvngx_dlssg.dll", @"bin\dlss", "nvngx_dlssg.dll", "8D59D49B36410DD6B62FEF2503A5871D347415BD85D943FA0848563A95DD50C7"),
            new ZipExtractItem("bin/x64/sl.interposer.dll", @"bin\streamline", "sl.interposer.dll", "B1D7395AEBD7B9722841D64DCF7433680020B6A8E421F851C16D5BA0C2182EDF"),
            new ZipExtractItem("bin/x64/sl.common.dll", @"bin\streamline", "sl.common.dll", "38EEA3B4209AFC455636EA372B5933D65FCC13BECEC6C84D101DCFC4D8648F75"),
            new ZipExtractItem("bin/x64/sl.dlss_g.dll", @"bin\streamline", "sl.dlss_g.dll", "3ED9538DF724993BEA8A050195A6A78B9C8C8A566D5B05ADE477AAB3C390E90F"),
            new ZipExtractItem("bin/x64/sl.reflex.dll", @"bin\streamline", "sl.reflex.dll", "443577E869352436FF7EC8F4D9C90418D3E95368436CE219261E0F4F07A38122"),
            new ZipExtractItem("bin/x64/sl.pcl.dll", @"bin\streamline", "sl.pcl.dll", "5698C38E722318681F215C9FE68E45B9BEDD51378ACC699D8EEE26E961E57770"),
            new ZipExtractItem("license.txt", @"bin\streamline", "license.txt", "7B6F23E7D6F3AD6292F9308D2B42CDC3D82AE4E9B2ABB55F230279D83BEDD43D")
        };

        public static int Install(string natezeeRoot, bool dlssCore, bool dlssFg, bool fsr, Action<int, string> report)
        {
            ServicePointManager.SecurityProtocol |= (SecurityProtocolType)3072;
            int updated = 0;

            List<FileItem> directQueue = new List<FileItem>();
            if (dlssCore) directQueue.AddRange(DlssItems);
            if (fsr) directQueue.AddRange(FsrItems);

            List<FileItem> pendingDirect = new List<FileItem>();
            foreach (FileItem item in directQueue)
            {
                string dst = Path.Combine(natezeeRoot, Path.Combine(item.SubDir, item.FileName));
                if (!MatchesSha256(dst, item.Sha256)) pendingDirect.Add(item);
            }

            List<ZipExtractItem> pendingZip = new List<ZipExtractItem>();
            if (dlssFg)
            {
                foreach (ZipExtractItem item in StreamlineItems)
                {
                    string dst = Path.Combine(natezeeRoot, Path.Combine(item.SubDir, item.FileName));
                    if (!MatchesSha256(dst, item.Sha256)) pendingZip.Add(item);
                }
            }

            int totalSteps = pendingDirect.Count + (pendingZip.Count > 0 ? 1 : 0);
            if (totalSteps == 0) { report(100, "All selected DLLs verified."); return 0; }

            int stepIdx = 0;
            foreach (FileItem item in pendingDirect)
            {
                string dstDir = Path.Combine(natezeeRoot, item.SubDir);
                Directory.CreateDirectory(dstDir);
                string dst = Path.Combine(dstDir, item.FileName);
                string tmp = dst + ".download.tmp";
                try
                {
                    int curStep = stepIdx;
                    DownloadAndVerify(item.Url, tmp, item.Sha256, (p, txt) =>
                    {
                        int overall = (int)Math.Round(((curStep + p / 100.0) / totalSteps) * 100.0);
                        report(overall, item.FileName + " " + txt);
                    });
                    if (File.Exists(dst)) File.Delete(dst);
                    File.Move(tmp, dst);
                    updated++;
                }
                finally { SafeDelete(tmp); }
                stepIdx++;
            }

            if (pendingZip.Count > 0)
            {
                string tmpZip = Path.Combine(Path.GetTempPath(), "natezee-streamline-" + Guid.NewGuid().ToString("N") + ".zip");
                try
                {
                    int curStep = stepIdx;
                    DownloadAndVerify(StreamlineUrl, tmpZip, StreamlineZipSha, (p, txt) =>
                    {
                        int overall = (int)Math.Round(((curStep + p / 100.0) / totalSteps) * 100.0);
                        report(overall, "Streamline SDK " + txt);
                    });

                    report(98, "Extracting Streamline & nvngx_dlssg.dll...");
                    using (ZipArchive zip = ZipFile.OpenRead(tmpZip))
                    {
                        foreach (ZipExtractItem item in pendingZip)
                        {
                            ZipArchiveEntry entry = zip.Entries.FirstOrDefault(e =>
                                string.Equals(e.FullName.Replace('\\', '/'), item.EntryPath, StringComparison.OrdinalIgnoreCase));
                            if (entry == null) throw new InvalidDataException("Missing archive entry: " + item.EntryPath);

                            string dstDir = Path.Combine(natezeeRoot, item.SubDir);
                            Directory.CreateDirectory(dstDir);
                            string dst = Path.Combine(dstDir, item.FileName);
                            string tmpFile = dst + ".extract.tmp";
                            try
                            {
                                entry.ExtractToFile(tmpFile, true);
                                string actual = ComputeSha256(tmpFile);
                                if (!string.Equals(actual, item.Sha256, StringComparison.OrdinalIgnoreCase))
                                    throw new InvalidDataException("SHA-256 mismatch for " + item.FileName);
                                if (File.Exists(dst)) File.Delete(dst);
                                File.Move(tmpFile, dst);
                                updated++;
                            }
                            finally { SafeDelete(tmpFile); }
                        }
                    }
                }
                finally { SafeDelete(tmpZip); }
            }

            report(100, "Verified.");
            return updated;
        }

        private static void DownloadAndVerify(string url, string destPath, string expectedSha256, Action<int, string> onProgress)
        {
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
            req.UserAgent = "NateZee-Launcher/1.0";
            req.AllowAutoRedirect = true;
            req.Timeout = 30000;
            req.ReadWriteTimeout = 30000;

            using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
            using (Stream input = resp.GetResponseStream())
            using (FileStream output = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None, 65536))
            {
                long total = resp.ContentLength;
                byte[] buf = new byte[65536];
                long received = 0;
                int lastPct = -1;
                long lastTick = 0;
                int read;
                while ((read = input.Read(buf, 0, buf.Length)) > 0)
                {
                    output.Write(buf, 0, read);
                    received += read;
                    long now = Environment.TickCount;
                    int pct = total > 0 ? (int)Math.Min(99, (received * 100L) / total) : 50;
                    if (pct != lastPct || (now - lastTick) >= 150)
                    {
                        lastPct = pct;
                        lastTick = now;
                        string detail = total > 0
                            ? string.Format(CultureInfo.InvariantCulture, "({0:F1} / {1:F1} MB)", received / 1048576.0, total / 1048576.0)
                            : string.Format(CultureInfo.InvariantCulture, "({0:F1} MB)", received / 1048576.0);
                        onProgress(pct, detail);
                    }
                }
            }

            onProgress(99, "Verifying SHA-256...");
            string actual = ComputeSha256(destPath);
            if (!string.Equals(actual, expectedSha256, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("SHA-256 mismatch for " + Path.GetFileName(destPath) + "\nExpected: " + expectedSha256 + "\nActual: " + actual);
        }

        private static bool MatchesSha256(string path, string expected)
        {
            if (!File.Exists(path)) return false;
            try { return string.Equals(ComputeSha256(path), expected, StringComparison.OrdinalIgnoreCase); }
            catch { return false; }
        }

        private static string ComputeSha256(string path)
        {
            using (SHA256 sha = SHA256.Create())
            using (FileStream fs = File.OpenRead(path))
            {
                byte[] hash = sha.ComputeHash(fs);
                return BitConverter.ToString(hash).Replace("-", "");
            }
        }

        private static void SafeDelete(string path)
        {
            try { if (File.Exists(path)) File.Delete(path); } catch { }
        }
    }

    static class AppUpdater
    {
        private const string ReleasesApiUrl = "https://api.github.com/repos/zeyadsoliiman/natezee/releases/latest";
        private const string ReleasesPageUrl = "https://github.com/zeyadsoliiman/natezee/releases";

        public sealed class ReleaseInfo
        {
            public string TagName = "";
            public string HtmlUrl = ReleasesPageUrl;
            public string Body = "";
            public string ZipUrl = "";
            public string ZipName = "";
            public long ZipSize = 0;
            public string ShaUrl = "";
        }

        public sealed class StagedUpdate
        {
            public string NatezeeRoot = "";
            public string ExePath = "";
            public string NewExePath = "";
            public string TempRoot = "";
        }

        public static void OpenReleasesPage() { OpenReleaseUrl(ReleasesPageUrl); }

        public static void OpenReleaseUrl(string url)
        {
            try
            {
                string target = string.IsNullOrEmpty(url) ? ReleasesPageUrl : url;
                if (target.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
                    Process.Start(new ProcessStartInfo(target) { UseShellExecute = true });
            }
            catch { }
        }

        public static bool IsNewer(string remoteTag, string currentVersion)
        {
            Version r, c;
            if (!TryParseVersion(remoteTag, out r) || !TryParseVersion(currentVersion, out c)) return false;
            return r > c;
        }

        public static bool TryParseVersion(string raw, out Version ver)
        {
            ver = null;
            if (string.IsNullOrWhiteSpace(raw)) return false;
            string s = raw.Trim();
            if (s.StartsWith("v", StringComparison.OrdinalIgnoreCase)) s = s.Substring(1);
            int dash = s.IndexOf('-');
            if (dash >= 0) s = s.Substring(0, dash);
            string[] parts = s.Split('.');
            if (parts.Length < 2 || parts.Length > 4) return false;
            int[] nums = new int[4];
            for (int i = 0; i < parts.Length; i++)
            {
                int n;
                if (!int.TryParse(parts[i], NumberStyles.Integer, CultureInfo.InvariantCulture, out n) || n < 0) return false;
                nums[i] = n;
            }
            ver = new Version(nums[0], nums[1], nums[2], nums[3]);
            return true;
        }

        public static string SummarizeNotes(string body, int maxChars)
        {
            if (string.IsNullOrWhiteSpace(body)) return "See GitHub release page for details.";
            StringBuilder sb = new StringBuilder();
            foreach (string rawLine in body.Replace("\r\n", "\n").Split('\n'))
            {
                string line = rawLine.Trim();
                if (line.Length == 0) continue;
                if (line.StartsWith("```")) break;
                if (line.StartsWith("### SHA-256", StringComparison.OrdinalIgnoreCase)) break;
                line = Regex.Replace(line, @"^#{1,6}\s*", "");
                line = line.Replace("**", "").Replace("`", "");
                if (sb.Length + line.Length + 1 > maxChars)
                {
                    if (sb.Length == 0) sb.Append(line.Substring(0, Math.Min(line.Length, maxChars)));
                    sb.Append("\n...");
                    break;
                }
                if (sb.Length > 0) sb.Append('\n');
                sb.Append(line);
            }
            return sb.Length > 0 ? sb.ToString() : "See GitHub release page for details.";
        }

        public static ReleaseInfo FetchLatestRelease(string currentVersion)
        {
            ServicePointManager.SecurityProtocol |= (SecurityProtocolType)3072;
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(ReleasesApiUrl);
            req.UserAgent = "NateZee-Launcher/" + currentVersion;
            req.Accept = "application/vnd.github+json";
            req.AllowAutoRedirect = true;
            req.Timeout = 15000;
            req.ReadWriteTimeout = 15000;

            string json;
            using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
            using (StreamReader sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                json = sr.ReadToEnd();

            Dictionary<string, object> root = MiniJson.Parse(json) as Dictionary<string, object>;
            if (root == null) throw new InvalidDataException("Invalid JSON response from GitHub.");

            ReleaseInfo info = new ReleaseInfo
            {
                TagName = MiniJson.GetStr(root, "tag_name"),
                HtmlUrl = MiniJson.GetStr(root, "html_url"),
                Body = MiniJson.GetStr(root, "body")
            };
            if (string.IsNullOrEmpty(info.HtmlUrl)) info.HtmlUrl = ReleasesPageUrl;

            List<object> assets = MiniJson.GetList(root, "assets");
            if (assets != null)
            {
                foreach (object o in assets)
                {
                    Dictionary<string, object> a = o as Dictionary<string, object>;
                    if (a == null) continue;
                    string name = MiniJson.GetStr(a, "name");
                    string url = MiniJson.GetStr(a, "browser_download_url");
                    long sz = MiniJson.GetLong(a, "size");
                    if (string.IsNullOrEmpty(name) || string.IsNullOrEmpty(url)) continue;

                    if (name.Equals("SHA256SUMS.txt", StringComparison.OrdinalIgnoreCase))
                    {
                        info.ShaUrl = url;
                    }
                    else if (name.EndsWith(".zip", StringComparison.OrdinalIgnoreCase) &&
                             (name.IndexOf("Win64", StringComparison.OrdinalIgnoreCase) >= 0 || string.IsNullOrEmpty(info.ZipUrl)))
                    {
                        info.ZipName = name;
                        info.ZipUrl = url;
                        info.ZipSize = sz;
                    }
                }
            }
            return info;
        }

        // The launcher and the game program share the name "natezee" (Windows ignores case), so they
        // are told apart by folder: the game program is the one in bin\.
        public static bool IsGameRunning()
        {
            int self = Process.GetCurrentProcess().Id;
            foreach (Process p in Process.GetProcessesByName("natezee"))
            {
                using (p)
                {
                    if (p.Id == self) continue;
                    try
                    {
                        string dir = Path.GetFileName(Path.GetDirectoryName(p.MainModule.FileName));
                        if (string.Equals(dir, "bin", StringComparison.OrdinalIgnoreCase)) return true;
                    }
                    catch (InvalidOperationException) { } // it ended meanwhile
                    catch (System.ComponentModel.Win32Exception) { return true; } // not readable: assume the game
                }
            }
            return false;
        }

        public static StagedUpdate DownloadAndStage(string natezeeRoot, ReleaseInfo rel, Action<int, string> report)
        {
            if (IsGameRunning())
                throw new InvalidOperationException("natezee.exe is currently running. Please close the game first.");

            ServicePointManager.SecurityProtocol |= (SecurityProtocolType)3072;
            string tempRoot = Path.Combine(Path.GetTempPath(), "natezee-update-" + Guid.NewGuid().ToString("N"));
            string zipPath = Path.Combine(tempRoot, string.IsNullOrEmpty(rel.ZipName) ? "update.zip" : rel.ZipName);
            string extractDir = Path.Combine(tempRoot, "extracted");
            Directory.CreateDirectory(tempRoot);

            try
            {
                DownloadFile(rel.ZipUrl, zipPath, (p, detail) =>
                {
                    int pct = (int)Math.Round(p * 0.75);
                    report(pct, "Downloading " + rel.TagName + " " + detail);
                });

                // An update that cannot be checked is not installed.
                report(77, "Verifying SHA-256...");
                string expected = string.IsNullOrEmpty(rel.ShaUrl) ? "" : FindShaForAsset(DownloadString(rel.ShaUrl), rel.ZipName);
                if (string.IsNullOrEmpty(expected))
                    throw new InvalidDataException("The release has no checksum for " + rel.ZipName + ".");
                string actual = ComputeSha256(zipPath);
                if (!string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("SHA-256 mismatch on " + rel.ZipName + "\nExpected: " + expected + "\nActual: " + actual);

                report(82, "Extracting update package...");
                ZipFile.ExtractToDirectory(zipPath, extractDir);

                string bundleRoot = ResolveBundleRoot(extractDir);
                string newLauncher = Path.Combine(bundleRoot, "NateZee.exe");
                string newNatezeeExe = Path.Combine(bundleRoot, @"bin\natezee.exe");
                if (!File.Exists(newLauncher) || !File.Exists(newNatezeeExe))
                    throw new InvalidDataException("Downloaded archive is missing NateZee.exe or bin\\natezee.exe.");

                report(90, "Installing updated binaries & shaders...");
                InstallBundlePreservingUserData(bundleRoot, natezeeRoot);

                string stagedLauncher = Path.Combine(natezeeRoot, "NateZee.exe.new");
                File.Copy(newLauncher, stagedLauncher, true);

                report(100, "Ready to restart.");
                return new StagedUpdate
                {
                    NatezeeRoot = natezeeRoot,
                    ExePath = Application.ExecutablePath,
                    NewExePath = stagedLauncher,
                    TempRoot = tempRoot
                };
            }
            catch
            {
                try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, true); } catch { }
                throw;
            }
        }

        public static void LaunchSwapperAndRestart(StagedUpdate staged)
        {
            int pid = Process.GetCurrentProcess().Id;
            string ps = string.Format(
                "$ErrorActionPreference='SilentlyContinue'\r\n" +
                "try {{ Wait-Process -Id {0} -Timeout 15 }} catch {{}}\r\n" +
                "Start-Sleep -Milliseconds 300\r\n" +
                "$exe = '{1}'\r\n" +
                "$new = '{2}'\r\n" +
                "$bak = $exe + '.bak'\r\n" +
                "for ($i = 0; $i -lt 25; $i++) {{\r\n" +
                "  try {{\r\n" +
                "    if (Test-Path -LiteralPath $exe) {{ Copy-Item -LiteralPath $exe -Destination $bak -Force }}\r\n" +
                "    Move-Item -LiteralPath $new -Destination $exe -Force\r\n" +
                "    break\r\n" +
                "  }} catch {{ Start-Sleep -Milliseconds 250 }}\r\n" +
                "}}\r\n" +
                "Remove-Item -LiteralPath '{3}' -Recurse -Force\r\n" +
                "if (Test-Path -LiteralPath $exe) {{ Start-Process -FilePath $exe -WorkingDirectory '{4}' }}\r\n",
                pid,
                EscapePsSingle(staged.ExePath),
                EscapePsSingle(staged.NewExePath),
                EscapePsSingle(staged.TempRoot),
                EscapePsSingle(staged.NatezeeRoot));

            string encoded = Convert.ToBase64String(Encoding.Unicode.GetBytes(ps));
            Process.Start(new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -EncodedCommand " + encoded,
                UseShellExecute = false,
                CreateNoWindow = true,
                WindowStyle = ProcessWindowStyle.Hidden
            });
        }

        private static string EscapePsSingle(string s) { return (s ?? "").Replace("'", "''"); }

        private static string ResolveBundleRoot(string extractDir)
        {
            if (File.Exists(Path.Combine(extractDir, "NateZee.exe"))) return extractDir;
            foreach (string sub in Directory.GetDirectories(extractDir))
            {
                if (File.Exists(Path.Combine(sub, "NateZee.exe"))) return sub;
            }
            return extractDir;
        }

        private static void InstallBundlePreservingUserData(string bundleRoot, string natezeeRoot)
        {
            // Backup current bin\natezee.exe once before replacing
            string dstNatezee = Path.Combine(natezeeRoot, @"bin\natezee.exe");
            if (File.Exists(dstNatezee))
            {
                try { File.Copy(dstNatezee, dstNatezee + ".before-update.bak", true); } catch { }
            }

            // Replace validated .dxil + .views/.interface shader-replace set cleanly (never touch shader-replace-disabled)
            string srcShaders = Path.Combine(bundleRoot, @"bin\shader-replace");
            if (Directory.Exists(srcShaders))
            {
                string dstShaders = Path.Combine(natezeeRoot, @"bin\shader-replace");
                Directory.CreateDirectory(dstShaders);
                string[] exts = new[] { "*.dxil", "*.views", "*.interface" };
                foreach (string ext in exts)
                {
                    foreach (string oldFile in Directory.GetFiles(dstShaders, ext))
                    {
                        try { File.Delete(oldFile); } catch { }
                    }
                    foreach (string srcFile in Directory.GetFiles(srcShaders, ext))
                    {
                        File.Copy(srcFile, Path.Combine(dstShaders, Path.GetFileName(srcFile)), true);
                    }
                }
            }

            CopyFilteredFiles(bundleRoot, bundleRoot, natezeeRoot);
            DeleteWarmManifests(natezeeRoot);
            try
            {
                string stampPath = Path.Combine(natezeeRoot, @"cache\shader-replace.stamp");
                if (File.Exists(stampPath)) File.Delete(stampPath);
            }
            catch { }
        }

        public static void DeleteWarmManifests(string natezeeRoot)
        {
            string cacheDir = Path.Combine(natezeeRoot, "cache");
            foreach (string parent in new[] { cacheDir, Path.Combine(cacheDir, "pipelines") })
            {
                if (!Directory.Exists(parent)) continue;
                try
                {
                    foreach (string blobDir in Directory.GetDirectories(parent, "blobs-windows-*"))
                    {
                        string mf = Path.Combine(blobDir, "warm-manifest-v1.bin");
                        if (File.Exists(mf)) { try { File.Delete(mf); } catch { } }
                    }
                }
                catch { }
            }
        }

        private static void CopyFilteredFiles(string root, string currentDir, string natezeeRoot)
        {
            foreach (string file in Directory.GetFiles(currentDir))
            {
                string rel = GetRelativePath(root, file);
                if (IsProtectedOrHandledRelPath(rel)) continue;
                string dst = Path.Combine(natezeeRoot, rel);
                string dstDir = Path.GetDirectoryName(dst);
                if (!string.IsNullOrEmpty(dstDir)) Directory.CreateDirectory(dstDir);
                File.Copy(file, dst, true);
            }
            foreach (string dir in Directory.GetDirectories(currentDir))
            {
                string rel = GetRelativePath(root, dir);
                if (IsProtectedOrHandledRelPath(rel + @"\")) continue;
                CopyFilteredFiles(root, dir, natezeeRoot);
            }
        }

        private static bool IsProtectedOrHandledRelPath(string rel)
        {
            string norm = rel.Replace('/', '\\').TrimStart('\\');
            if (norm.Equals("NateZee.exe", StringComparison.OrdinalIgnoreCase)) return true;
            if (norm.StartsWith(@"bin\shader-replace\", StringComparison.OrdinalIgnoreCase) || norm.Equals(@"bin\shader-replace", StringComparison.OrdinalIgnoreCase)) return true;
            if (norm.StartsWith(@"data\", StringComparison.OrdinalIgnoreCase) || norm.Equals("data", StringComparison.OrdinalIgnoreCase)) return true;
            if (norm.StartsWith(@"logs\", StringComparison.OrdinalIgnoreCase) || norm.Equals("logs", StringComparison.OrdinalIgnoreCase)) return true;
            if (norm.StartsWith(@"mods\", StringComparison.OrdinalIgnoreCase) || norm.Equals("mods", StringComparison.OrdinalIgnoreCase)) return true;
            if (norm.StartsWith(@"cache\", StringComparison.OrdinalIgnoreCase) || norm.Equals("cache", StringComparison.OrdinalIgnoreCase)) return true;
            if (norm.StartsWith(@"bin\dlss\", StringComparison.OrdinalIgnoreCase) || norm.StartsWith(@"bin\fsr\", StringComparison.OrdinalIgnoreCase) || norm.StartsWith(@"bin\streamline\", StringComparison.OrdinalIgnoreCase)) return true;
            if (norm.EndsWith(".ini", StringComparison.OrdinalIgnoreCase) || norm.EndsWith(".bak", StringComparison.OrdinalIgnoreCase) || norm.Equals("game-dir.txt", StringComparison.OrdinalIgnoreCase)) return true;
            return false;
        }

        private static string GetRelativePath(string baseDir, string fullPath)
        {
            string b = baseDir.TrimEnd('\\') + "\\";
            return fullPath.StartsWith(b, StringComparison.OrdinalIgnoreCase) ? fullPath.Substring(b.Length) : Path.GetFileName(fullPath);
        }

        private static string FindShaForAsset(string shaSumsText, string fileName)
        {
            if (string.IsNullOrEmpty(shaSumsText) || string.IsNullOrEmpty(fileName)) return "";
            foreach (string raw in shaSumsText.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
            {
                Match m = Regex.Match(raw.Trim(), @"^([0-9A-Fa-f]{64})\s+\*?(.+)$");
                if (!m.Success) continue;
                string name = Path.GetFileName(m.Groups[2].Value.Trim());
                if (string.Equals(name, fileName, StringComparison.OrdinalIgnoreCase))
                    return m.Groups[1].Value;
            }
            return "";
        }

        private static string DownloadString(string url)
        {
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
            req.UserAgent = "NateZee-Launcher/1.0";
            req.AllowAutoRedirect = true;
            req.Timeout = 15000;
            using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
            using (StreamReader sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                return sr.ReadToEnd();
        }

        private static void DownloadFile(string url, string destPath, Action<int, string> onProgress)
        {
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
            req.UserAgent = "NateZee-Launcher/1.0";
            req.AllowAutoRedirect = true;
            req.Timeout = 30000;
            req.ReadWriteTimeout = 30000;

            using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
            using (Stream input = resp.GetResponseStream())
            using (FileStream output = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None, 65536))
            {
                long total = resp.ContentLength;
                byte[] buf = new byte[65536];
                long received = 0;
                int lastPct = -1;
                long lastTick = 0;
                int read;
                while ((read = input.Read(buf, 0, buf.Length)) > 0)
                {
                    output.Write(buf, 0, read);
                    received += read;
                    long now = Environment.TickCount;
                    int pct = total > 0 ? (int)Math.Min(99, (received * 100L) / total) : 50;
                    if (pct != lastPct || (now - lastTick) >= 150)
                    {
                        lastPct = pct;
                        lastTick = now;
                        string detail = total > 0
                            ? string.Format(CultureInfo.InvariantCulture, "({0:F1} / {1:F1} MB)", received / 1048576.0, total / 1048576.0)
                            : string.Format(CultureInfo.InvariantCulture, "({0:F1} MB)", received / 1048576.0);
                        onProgress(pct, detail);
                    }
                }
            }
        }

        private static string ComputeSha256(string path)
        {
            using (SHA256 sha = SHA256.Create())
            using (FileStream fs = File.OpenRead(path))
                return BitConverter.ToString(sha.ComputeHash(fs)).Replace("-", "");
        }
    }

    static class MiniJson
    {
        public static object Parse(string json)
        {
            if (string.IsNullOrEmpty(json)) return null;
            int idx = 0;
            return ParseValue(json, ref idx);
        }

        public static string GetStr(Dictionary<string, object> obj, string key)
        {
            object v;
            return obj != null && obj.TryGetValue(key, out v) && v != null ? v.ToString() : "";
        }

        public static long GetLong(Dictionary<string, object> obj, string key)
        {
            object v;
            if (obj == null || !obj.TryGetValue(key, out v) || v == null) return 0;
            if (v is long) return (long)v;
            if (v is double) return (long)(double)v;
            long n;
            return long.TryParse(v.ToString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out n) ? n : 0;
        }

        public static List<object> GetList(Dictionary<string, object> obj, string key)
        {
            object v;
            return obj != null && obj.TryGetValue(key, out v) ? v as List<object> : null;
        }

        private static void SkipWs(string s, ref int i)
        {
            while (i < s.Length && char.IsWhiteSpace(s[i])) i++;
        }

        private static object ParseValue(string s, ref int i)
        {
            SkipWs(s, ref i);
            if (i >= s.Length) return null;
            char c = s[i];
            if (c == '{') return ParseObject(s, ref i);
            if (c == '[') return ParseArray(s, ref i);
            if (c == '"') return ParseString(s, ref i);
            if (c == 't' && i + 4 <= s.Length && s.Substring(i, 4) == "true") { i += 4; return true; }
            if (c == 'f' && i + 5 <= s.Length && s.Substring(i, 5) == "false") { i += 5; return false; }
            if (c == 'n' && i + 4 <= s.Length && s.Substring(i, 4) == "null") { i += 4; return null; }
            return ParseNumber(s, ref i);
        }

        private static Dictionary<string, object> ParseObject(string s, ref int i)
        {
            Dictionary<string, object> map = new Dictionary<string, object>(StringComparer.Ordinal);
            i++; // '{'
            while (true)
            {
                SkipWs(s, ref i);
                if (i >= s.Length) break;
                if (s[i] == '}') { i++; break; }
                string key = ParseString(s, ref i);
                SkipWs(s, ref i);
                if (i < s.Length && s[i] == ':') i++;
                map[key] = ParseValue(s, ref i);
                SkipWs(s, ref i);
                if (i < s.Length && s[i] == ',') i++;
            }
            return map;
        }

        private static List<object> ParseArray(string s, ref int i)
        {
            List<object> list = new List<object>();
            i++; // '['
            while (true)
            {
                SkipWs(s, ref i);
                if (i >= s.Length) break;
                if (s[i] == ']') { i++; break; }
                list.Add(ParseValue(s, ref i));
                SkipWs(s, ref i);
                if (i < s.Length && s[i] == ',') i++;
            }
            return list;
        }

        private static string ParseString(string s, ref int i)
        {
            StringBuilder sb = new StringBuilder();
            i++; // '"'
            while (i < s.Length)
            {
                char c = s[i++];
                if (c == '"') break;
                if (c == '\\' && i < s.Length)
                {
                    char e = s[i++];
                    if (e == '"' || e == '\\' || e == '/') sb.Append(e);
                    else if (e == 'b') sb.Append('\b');
                    else if (e == 'f') sb.Append('\f');
                    else if (e == 'n') sb.Append('\n');
                    else if (e == 'r') sb.Append('\r');
                    else if (e == 't') sb.Append('\t');
                    else if (e == 'u' && i + 4 <= s.Length)
                    {
                        int code;
                        if (int.TryParse(s.Substring(i, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out code))
                            sb.Append((char)code);
                        i += 4;
                    }
                }
                else sb.Append(c);
            }
            return sb.ToString();
        }

        private static object ParseNumber(string s, ref int i)
        {
            int start = i;
            bool isFloat = false;
            while (i < s.Length)
            {
                char c = s[i];
                if (c == '.' || c == 'e' || c == 'E') isFloat = true;
                if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') i++;
                else break;
            }
            string raw = s.Substring(start, i - start);
            if (isFloat)
            {
                double d;
                if (double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out d)) return d;
            }
            else
            {
                long l;
                if (long.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out l)) return l;
            }
            return 0L;
        }
    }
}
