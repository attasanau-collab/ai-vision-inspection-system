-- ============================================================================
-- Mobile Quality Inspection System — Supabase PostgreSQL Schema
-- Run this SQL once in Supabase SQL Editor:
-- https://supabase.com/dashboard/project/jjcatkhlwxvdnsrifkxp/sql/new
-- Safe to re-run (CREATE TABLE IF NOT EXISTS + ALTER TABLE ADD COLUMN IF NOT EXISTS)
-- ============================================================================

CREATE TABLE IF NOT EXISTS public.products (
    id BIGSERIAL PRIMARY KEY,
    product_id TEXT NOT NULL UNIQUE,
    part_number TEXT NOT NULL DEFAULT '',
    product_name TEXT NOT NULL,
    material TEXT NOT NULL DEFAULT '',
    work_order TEXT NOT NULL DEFAULT '',
    standard_width_mm DOUBLE PRECISION,
    standard_height_mm DOUBLE PRECISION,
    tolerance_mm DOUBLE PRECISION DEFAULT 2.0,
    pixels_per_mm DOUBLE PRECISION DEFAULT 0.0,
    defect_only_mode BOOLEAN NOT NULL DEFAULT TRUE,
    notes TEXT DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.inspection_records (
    id BIGSERIAL PRIMARY KEY,
    inspection_code TEXT NOT NULL UNIQUE,
    product_id TEXT NOT NULL DEFAULT '',
    part_number TEXT NOT NULL DEFAULT '',
    product_name TEXT NOT NULL DEFAULT '',
    material TEXT NOT NULL DEFAULT '',
    work_order TEXT NOT NULL DEFAULT '',
    original_image_url TEXT NOT NULL DEFAULT '',
    annotated_image_url TEXT NOT NULL DEFAULT '',
    decision TEXT NOT NULL DEFAULT 'REVIEW',
    decision_reason TEXT NOT NULL DEFAULT '',
    model_used TEXT NOT NULL DEFAULT '',
    model_ready BOOLEAN NOT NULL DEFAULT FALSE,
    defect_count INTEGER NOT NULL DEFAULT 0,
    ok_region_count INTEGER NOT NULL DEFAULT 0,
    avg_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    opencv_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    detections JSONB NOT NULL DEFAULT '[]'::jsonb,
    measurement JSONB NOT NULL DEFAULT '{}'::jsonb,
    verifications JSONB NOT NULL DEFAULT '[]'::jsonb,
    processing_time_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    defect_only_mode BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.system_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.training_samples (
    id BIGSERIAL PRIMARY KEY,
    product_id TEXT NOT NULL DEFAULT 'GENERAL',
    sample_type TEXT NOT NULL DEFAULT 'NG',
    image_name TEXT NOT NULL DEFAULT '',
    image_data_url TEXT NOT NULL DEFAULT '',
    image_width INTEGER NOT NULL DEFAULT 0,
    image_height INTEGER NOT NULL DEFAULT 0,
    annotations JSONB NOT NULL DEFAULT '[]'::jsonb,
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Safe column upgrades for pre-existing tables
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS product_id TEXT;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS part_number TEXT NOT NULL DEFAULT '';
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS product_name TEXT NOT NULL DEFAULT '';
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS material TEXT NOT NULL DEFAULT '';
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS work_order TEXT NOT NULL DEFAULT '';
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS standard_width_mm DOUBLE PRECISION;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS standard_height_mm DOUBLE PRECISION;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS tolerance_mm DOUBLE PRECISION DEFAULT 2.0;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS pixels_per_mm DOUBLE PRECISION DEFAULT 0.0;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS defect_only_mode BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS product_category TEXT NOT NULL DEFAULT 'GENERAL';
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS critical_zones JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS defect_criteria JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS calibration JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS active_models JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS notes TEXT DEFAULT '';
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE public.products ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS inspection_code TEXT;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS product_id TEXT NOT NULL DEFAULT '';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS part_number TEXT NOT NULL DEFAULT '';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS product_name TEXT NOT NULL DEFAULT '';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS material TEXT NOT NULL DEFAULT '';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS work_order TEXT NOT NULL DEFAULT '';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS original_image_url TEXT NOT NULL DEFAULT '';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS annotated_image_url TEXT NOT NULL DEFAULT '';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS decision TEXT NOT NULL DEFAULT 'REVIEW';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS decision_reason TEXT NOT NULL DEFAULT '';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS model_used TEXT NOT NULL DEFAULT '';
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS model_ready BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS defect_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS ok_region_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS avg_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS opencv_summary JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS detections JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS measurement JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS verifications JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS processing_time_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS defect_only_mode BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE public.inspection_records ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

-- Relax legacy NOT NULL constraints from older schemas if present
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'inspection_records' AND column_name = 'original_image_path'
    ) THEN
        ALTER TABLE public.inspection_records ALTER COLUMN original_image_path DROP NOT NULL;
        ALTER TABLE public.inspection_records ALTER COLUMN original_image_path SET DEFAULT '';
    END IF;
END $$;

ALTER TABLE public.system_settings ADD COLUMN IF NOT EXISTS setting_key TEXT;
ALTER TABLE public.system_settings ADD COLUMN IF NOT EXISTS setting_value TEXT NOT NULL DEFAULT '';
ALTER TABLE public.system_settings ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS product_id TEXT NOT NULL DEFAULT 'GENERAL';
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS sample_type TEXT NOT NULL DEFAULT 'NG';
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS image_name TEXT NOT NULL DEFAULT '';
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS image_data_url TEXT NOT NULL DEFAULT '';
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS image_width INTEGER NOT NULL DEFAULT 0;
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS image_height INTEGER NOT NULL DEFAULT 0;
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS annotations JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS dataset_status TEXT NOT NULL DEFAULT 'VERIFIED';
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS camera_angle TEXT NOT NULL DEFAULT 'Front';
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS roi_bbox JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS ai_pre_annotations JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS source_inspection_code TEXT NOT NULL DEFAULT '';
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS is_primary BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS notes TEXT NOT NULL DEFAULT '';
ALTER TABLE public.training_samples ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

CREATE TABLE IF NOT EXISTS public.model_versions (
    id BIGSERIAL PRIMARY KEY,
    model_id TEXT NOT NULL UNIQUE,
    product_id TEXT NOT NULL DEFAULT 'GENERAL',
    product_category TEXT NOT NULL DEFAULT 'GENERAL',
    model_type TEXT NOT NULL DEFAULT 'patchcore',
    version TEXT NOT NULL,
    dataset_version TEXT NOT NULL DEFAULT 'ds-1',
    artifact_path TEXT NOT NULL DEFAULT '',
    training_params JSONB NOT NULL DEFAULT '{}'::jsonb,
    validation_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    approval_status TEXT NOT NULL DEFAULT 'CANDIDATE',
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE public.model_versions ENABLE ROW LEVEL SECURITY;
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'model_versions' AND policyname = 'model_versions_public_all') THEN
        CREATE POLICY model_versions_public_all ON public.model_versions FOR ALL TO anon, authenticated USING (true) WITH CHECK (true);
    END IF;
END $$;

-- Unique constraints & indexes for upsert and filtering
CREATE UNIQUE INDEX IF NOT EXISTS uq_products_product_id ON public.products (product_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_inspection_records_code ON public.inspection_records (inspection_code);
CREATE UNIQUE INDEX IF NOT EXISTS uq_system_settings_key ON public.system_settings (setting_key);
CREATE INDEX IF NOT EXISTS idx_inspection_records_created_at ON public.inspection_records (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inspection_records_decision ON public.inspection_records (decision);
CREATE INDEX IF NOT EXISTS idx_inspection_records_product_id ON public.inspection_records (product_id);

-- Row Level Security (RLS) so the Publishable Key works safely from mobile browsers
ALTER TABLE public.products ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.inspection_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.system_settings ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.training_samples ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'products' AND policyname = 'products_public_all') THEN
        CREATE POLICY products_public_all ON public.products FOR ALL TO anon, authenticated USING (true) WITH CHECK (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'inspection_records' AND policyname = 'inspection_records_public_all') THEN
        CREATE POLICY inspection_records_public_all ON public.inspection_records FOR ALL TO anon, authenticated USING (true) WITH CHECK (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'system_settings' AND policyname = 'system_settings_public_all') THEN
        CREATE POLICY system_settings_public_all ON public.system_settings FOR ALL TO anon, authenticated USING (true) WITH CHECK (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'training_samples' AND policyname = 'training_samples_public_all') THEN
        CREATE POLICY training_samples_public_all ON public.training_samples FOR ALL TO anon, authenticated USING (true) WITH CHECK (true);
    END IF;
END $$;

-- Reload PostgREST schema cache immediately
NOTIFY pgrst, 'reload schema';
